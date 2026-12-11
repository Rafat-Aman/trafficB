"""OpenStreetMap -> the static 3D scene of the corridor (roads, footbridges, buildings, green areas, trees, rail).

Source: one OSM API `map` call for a small box around the corridor (api.openstreetmap.org/api/0.6/map, the raw .osm
XML), saved once and read from disk afterwards. OSM data is ODbL: every view that draws it must say
"(c) OpenStreetMap contributors". No Google content is used anywhere (the repo's R-8 rule: Google data never goes on a
non-Google map).

Coordinates: local metres, x east and y north of ORIGIN (an equirectangular projection; over 3 km its error is
millimetres). The corridor is the one-way carriageway the cameras look along (site.OSM_WAY); `s` is the distance
along it from its first node, and a lateral offset is positive to the RIGHT of the direction of travel.

Lane lines are NOT invented here: OSM gives the lane count and the centre line; where a camera sees paint, the
calibration (surveillance/corridor/calib.py) measures the real lane lines and the viewer draws those.
"""

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

R_EARTH = 6371008.8
ORIGIN = (23.8180, 90.4135)      # near the Shewra footbridge: the middle of the three cameras
KEEP_M = 380.0                   # draw what lies within this distance of the corridor
LANE_W = 3.5                     # metres per lane where OSM gives only a count (drawing only)
LEVEL_H = 3.2                    # metres per storey for buildings with building:levels
DEFAULT_LEVELS = {"house": 2, "residential": 3, "apartments": 5, "commercial": 4, "retail": 2, "industrial": 2,
                  "school": 3, "hospital": 5, "roof": 1, "shed": 1, "garage": 1, "hut": 1, "kiosk": 1,
                  "construction": 2, "yes": 3}
ROAD_WIDTH = {"motorway": 3 * LANE_W, "trunk": 4 * LANE_W, "primary": 3 * LANE_W, "secondary": 2 * LANE_W,
              "tertiary": 2 * LANE_W, "motorway_link": LANE_W + 1, "trunk_link": LANE_W + 1,
              "primary_link": LANE_W + 1, "residential": 6.0, "unclassified": 6.0, "service": 4.0,
              "living_street": 5.0, "footway": 2.0, "pedestrian": 3.0, "path": 1.5, "steps": 2.0, "cycleway": 2.0,
              "track": 3.0}
AREA_KIND = {("leisure", "park"): "park", ("leisure", "golf_course"): "golf", ("leisure", "pitch"): "pitch",
             ("leisure", "garden"): "park", ("landuse", "grass"): "grass", ("landuse", "forest"): "trees",
             ("natural", "wood"): "trees", ("natural", "scrub"): "grass", ("landuse", "recreation_ground"): "park",
             ("natural", "water"): "water", ("landuse", "basin"): "water", ("landuse", "reservoir"): "water",
             ("amenity", "parking"): "parking", ("landuse", "military"): "military", ("landuse", "railway"): "rail",
             ("natural", "grassland"): "grass", ("landuse", "meadow"): "grass", ("landuse", "village_green"): "grass"}


def to_xy(lat, lon, origin=ORIGIN):
    lat0, lon0 = origin
    k = math.pi / 180.0 * R_EARTH
    return (lon - lon0) * math.cos(math.radians(lat0)) * k, (lat - lat0) * k


def to_latlon(x, y, origin=ORIGIN):
    lat0, lon0 = origin
    k = math.pi / 180.0 * R_EARTH
    return lat0 + y / k, lon0 + x / (k * math.cos(math.radians(lat0)))


class Polyline:
    """A 2-D polyline with arc length: point / direction / normal at distance s, and the projection of a point."""

    def __init__(self, pts):
        self.p = np.asarray(pts, np.float64)
        seg = np.diff(self.p, axis=0)
        self.len = np.hypot(seg[:, 0], seg[:, 1])
        keep = np.concatenate([[True], self.len > 1e-6])
        self.p = self.p[keep]
        seg = np.diff(self.p, axis=0)
        self.len = np.hypot(seg[:, 0], seg[:, 1])
        self.cum = np.concatenate([[0.0], np.cumsum(self.len)])
        self.dir = seg / self.len[:, None]
        self.length = float(self.cum[-1])

    def at(self, s):
        """(point, unit direction) at arc length s (clamped to the ends, extrapolated straight beyond them)."""
        s = float(s)
        i = int(np.clip(np.searchsorted(self.cum, s) - 1, 0, len(self.dir) - 1))
        d = self.dir[i]
        return self.p[i] + d * (s - self.cum[i]), d

    def frame(self, s, lateral=0.0):
        """World point at arc length s, `lateral` metres to the RIGHT of the direction of travel."""
        p, d = self.at(s)
        right = np.array([d[1], -d[0]])
        return p + right * lateral

    def project(self, q):
        """(s, lateral to the right, distance) of world point q."""
        q = np.asarray(q, np.float64)
        a = self.p[:-1]
        t = np.clip(np.einsum("ij,ij->i", q - a, self.dir), 0, self.len)
        c = a + self.dir * t[:, None]
        dist = np.hypot(*(q - c).T)
        i = int(np.argmin(dist))
        d = self.dir[i]
        lat = float((q - c[i]) @ np.array([d[1], -d[0]]))
        return float(self.cum[i] + t[i]), lat, float(dist[i])

    def smoothed_dir(self, s, half=15.0):
        """Direction of the chord from s-half to s+half (steadier than one segment's)."""
        a, _ = self.at(s - half)
        b, _ = self.at(s + half)
        v = b - a
        return v / max(1e-9, np.hypot(*v))


def parse(osm_path):
    root = ET.parse(str(osm_path)).getroot()
    nodes, node_tags = {}, {}
    for n in root.iter("node"):
        nodes[n.get("id")] = (float(n.get("lat")), float(n.get("lon")))
        t = {x.get("k"): x.get("v") for x in n.iter("tag")}
        if t:
            node_tags[n.get("id")] = t
    ways = {}
    for w in root.iter("way"):
        ways[w.get("id")] = ([nd.get("ref") for nd in w.iter("nd")], {x.get("k"): x.get("v") for x in w.iter("tag")})
    rels = []
    for r in root.iter("relation"):
        t = {x.get("k"): x.get("v") for x in r.iter("tag")}
        mem = [(m.get("type"), m.get("ref"), m.get("role")) for m in r.iter("member")]
        rels.append((r.get("id"), mem, t))
    return nodes, node_tags, ways, rels


def _num(v):
    try:
        return float(str(v).split()[0].replace(",", "."))
    except (TypeError, ValueError):
        return None


def build_scene(osm_path, corridor_way, origin=ORIGIN, keep_m=KEEP_M):
    nodes, node_tags, ways, rels = parse(osm_path)
    xy = {k: to_xy(*v, origin=origin) for k, v in nodes.items()}

    def line(nds):
        return [xy[i] for i in nds if i in xy]

    if str(corridor_way) not in ways:
        raise KeyError(f"way {corridor_way} is not in {osm_path}")
    cw_nds, cw_tags = ways[str(corridor_way)]
    corridor = Polyline(line(cw_nds))

    def near(pts):
        return any(corridor.project(p)[2] <= keep_m for p in pts[:: max(1, len(pts) // 6)] + [pts[-1]])

    r1 = lambda p: [round(p[0], 1), round(p[1], 1)]
    out = {"origin": {"lat": origin[0], "lon": origin[1]},
           "attribution": "(c) OpenStreetMap contributors, ODbL",
           "corridor": {"way": int(corridor_way), "name": cw_tags.get("name:en") or cw_tags.get("name"),
                        "lanes": int(cw_tags.get("lanes", 4)), "maxspeed": cw_tags.get("maxspeed"),
                        "length": round(corridor.length, 1), "line": [r1(p) for p in corridor.p]},
           "roads": [], "footbridges": [], "buildings": [], "areas": [], "trees": [], "rail": [], "stops": []}
    for wid, (nds, t) in ways.items():
        pts = line(nds)
        if len(pts) < 2 or not near(pts):
            continue
        hw = t.get("highway")
        if hw:
            lanes = _num(t.get("lanes"))
            width = _num(t.get("width")) or (lanes * LANE_W if lanes else ROAD_WIDTH.get(hw, 4.0))
            bridge = t.get("bridge") not in (None, "no")
            rec = {"id": int(wid), "cls": hw, "name": t.get("name:en") or t.get("name"), "lanes": lanes,
                   "oneway": t.get("oneway") == "yes", "width": round(width, 1), "layer": int(_num(t.get("layer")) or 0),
                   "bridge": bridge, "line": [r1(p) for p in pts]}
            if hw in ("footway", "pedestrian", "steps", "path") and bridge:
                s, lat, dist = min((corridor.project(p) for p in pts), key=lambda v: v[2])
                rec["s"] = round(s, 1)
                rec["dist_to_corridor"] = round(dist, 1)
                out["footbridges"].append(rec)
            else:
                out["roads"].append(rec)
            continue
        if t.get("railway") in ("rail", "light_rail", "subway", "narrow_gauge"):
            out["rail"].append({"id": int(wid), "kind": t["railway"], "bridge": t.get("bridge") not in (None, "no"),
                                "layer": int(_num(t.get("layer")) or 0), "line": [r1(p) for p in pts]})
            continue
        closed = len(nds) > 3 and nds[0] == nds[-1]
        if "building" in t and closed:
            h = _num(t.get("height"))
            lv = _num(t.get("building:levels"))
            if h is None:
                h = (lv or DEFAULT_LEVELS.get(t.get("building"), 3)) * LEVEL_H
            minh = _num(t.get("min_height")) or 0.0
            out["buildings"].append({"h": round(h, 1), "min": round(minh, 1), "kind": t.get("building"),
                                     "poly": [r1(p) for p in pts[:-1]]})
            continue
        kind = next((AREA_KIND[(k, t[k])] for k in ("leisure", "landuse", "natural", "amenity")
                     if (k, t.get(k)) in AREA_KIND), None)
        if kind and closed:
            out["areas"].append({"kind": kind, "poly": [r1(p) for p in pts[:-1]]})
        elif t.get("natural") == "tree_row":
            out["trees"].extend(r1(p) for p in pts)
    # multipolygon buildings / areas: outer rings only (enough for a backdrop)
    for rid, mem, t in rels:
        if t.get("type") != "multipolygon":
            continue
        rings = [line(ways[ref][0]) for typ, ref, role in mem if typ == "way" and role in ("outer", "") and ref in ways]
        rings = [r for r in rings if len(r) > 3 and near(r)]
        if not rings:
            continue
        if "building" in t:
            h = _num(t.get("height")) or (_num(t.get("building:levels")) or DEFAULT_LEVELS.get(t.get("building"), 3)) * LEVEL_H
            for r in rings:
                out["buildings"].append({"h": round(h, 1), "min": 0.0, "kind": t.get("building"), "poly": [r1(p) for p in r[:-1]]})
        else:
            kind = next((AREA_KIND[(k, t[k])] for k in ("leisure", "landuse", "natural", "amenity")
                         if (k, t.get(k)) in AREA_KIND), None)
            if kind:
                for r in rings:
                    out["areas"].append({"kind": kind, "poly": [r1(p) for p in r[:-1]]})
    for nid, t in node_tags.items():
        if nid not in xy or corridor.project(xy[nid])[2] > keep_m:
            continue
        if t.get("natural") == "tree":
            out["trees"].append(r1(xy[nid]))
        elif t.get("highway") == "bus_stop" or t.get("public_transport") in ("platform", "stop_position"):
            s, lat, dist = corridor.project(xy[nid])
            out["stops"].append({"name": t.get("name:en") or t.get("name"), "xy": r1(xy[nid]), "s": round(s, 1),
                                 "lateral": round(lat, 1)})
    return out, corridor


def write_scene(osm_path, out_path, corridor_way):
    scene, corridor = build_scene(osm_path, corridor_way)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(scene, separators=(",", ":")) + "\n")
    return scene, corridor
