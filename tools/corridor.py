#!/usr/bin/env python3
"""Multi-camera corridor (Kuril -> Shewra -> Kurmitola, 2026-12-11): the command line. See docs/CORRIDOR.md.

On the laptop, before the GPU run:
    .venv/bin/python tools/corridor.py refs [--data dataset11december] [--refs DIR] [--samples 24] [--only STEM,...]
        picks each recording's reference view: the sampled frame the others drift least from (stabilisation and
        calibration both use it). Writes <refs>/<stem>.png (grey, work size; goes to the pod), <stem>_full.jpg and
        refs.json.

On the GPU pod (tools/pod_corridor.sh runs these):
    python tools/corridor.py fetch --dest DIR
        the 7 original recordings from the shared Drive folder, sizes checked against the site manifest
    python tools/corridor.py harvest --video V --out CACHE [--imgsz 1920] [--step 1] [--refs DIR]
                                     [--no-plates] [--no-proxy] [--start F] [--stop F]
        one decode pass: detection + BoT-SORT tracks (the field-test harvest) + the plate harvester + the corridor
        consumer (stabilisation, vehicle crops, browser copy)
    python tools/corridor.py embed --out CACHE [--device cuda]
        the team's ReID network over the kept crops: one vector, colour and thumbnails per track
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_DATA = ROOT / "dataset11december"
DEFAULT_REFS = DEFAULT_DATA / "corridor" / "refs"


def cmd_refs(a):
    import cv2
    import numpy as np
    from surveillance.corridor import site, stabilize as S
    from surveillance.fieldtest.video import VideoReader

    recs = site.load(a.data, with_frames=False)
    out = Path(a.refs)
    out.mkdir(parents=True, exist_ok=True)
    js = out / "refs.json"
    summary = json.loads(js.read_text()) if js.exists() else {}
    only = set(a.only.split(",")) if a.only else None
    for r in site.all_recordings(recs):
        if only and r.stem not in only:
            continue
        t0 = time.time()
        with VideoReader(str(r.path)) as vr:
            sw, sh, scale = S.work_size(vr.width, vr.height)
            n = vr.n_frames
            fs = sorted(set(np.linspace(n * 0.03, n * 0.97, a.samples).astype(int).tolist()))
            smalls, views = {}, {}
            for f in fs:
                img = vr.read_at(int(f))
                smalls[f] = S.to_work(img, (sw, sh))
                views[f] = S.View(cv2.cvtColor(smalls[f], cv2.COLOR_BGR2GRAY))
            # the medoid: the sample whose view the others are nearest to (median corner shift)
            score = {}
            for f in fs:
                shifts = []
                for g in fs:
                    if g == f:
                        continue
                    m = S.match(views[g], views[f])
                    shifts.append(S.corner_shift(m[0], (sh, sw)) if m else 1e4)
                score[f] = float(np.median(shifts))
            best = min(fs, key=lambda f: score[f])
            full = vr.read_at(int(best))
        cv2.imwrite(str(out / f"{r.stem}.png"), cv2.cvtColor(smalls[best], cv2.COLOR_BGR2GRAY))
        cv2.imwrite(str(out / f"{r.stem}_work.jpg"), smalls[best], [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(out / f"{r.stem}_full.jpg"), full, [cv2.IMWRITE_JPEG_QUALITY, 95])
        unmatched = sum(1 for f in fs if score[f] >= 1e4)
        summary[r.stem] = {"camera": r.camera, "f_ref": int(best), "work_size": [sw, sh], "scale": scale,
                           "display_size": [int(full.shape[1]), int(full.shape[0])],
                           "median_shift_px": round(score[best], 1),
                           "shift_by_sample": {str(f): round(v, 1) for f, v in score.items()},
                           "samples": len(fs), "unmatched_samples": unmatched}
        js.write_text(json.dumps(summary, indent=1) + "\n")
        print(f"{r.camera:9} {r.stem}: reference frame {best} (median drift of the others {score[best]:.1f} px at "
              f"{sw}x{sh}), {time.time() - t0:.0f} s", flush=True)


CALIB_DIR = DEFAULT_DATA / "corridor" / "calib"


def _ref_boxes(img, model_path, imgsz=1280):
    from ultralytics import YOLO
    m = YOLO(model_path)
    r = m.predict(img, imgsz=imgsz, conf=0.2, verbose=False, device="cpu")[0]
    return [tuple(float(v) for v in b) for b in r.boxes.xyxy.tolist()]


def cmd_calib_detect(a):
    import cv2
    from surveillance.corridor import calib
    refs = Path(a.refs)
    out = Path(a.calib)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((refs / "refs.json").read_text())
    for stem in (a.only.split(",") if a.only else meta):
        img = cv2.imread(str(refs / f"{stem}_work.jpg"))
        boxes = _ref_boxes(img, a.model)
        det, mask = calib.detect(img, boxes)
        det["boxes"] = [[round(v, 1) for v in b] for b in boxes]
        (out / f"{stem}_det.json").write_text(json.dumps(det) + "\n")
        cv2.imwrite(str(out / f"{stem}_rays.jpg"), calib.draw_detection(img, det), [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(str(out / f"{stem}_paint.png"), mask)
        print(f"{stem}: vp {det['vp']}, {det['n_segments']} segments ({det['n_vp_inliers']} at the vp), "
              f"{len(det['rays'])} rays, {len(boxes)} vehicles masked")
        for r in det["rays"]:
            print(f"   ray {r['id']:2d} angle {r['alpha_deg']:7.2f}  paint {r['paint_share']:.2f}  runs {r['n_runs']:3d}  "
                  f"support {r['support']:.0f}")


def cmd_calib_fit(a):
    import cv2
    from surveillance.corridor import calib
    refs, out = Path(a.refs), Path(a.calib)
    det = json.loads((out / f"{a.stem}_det.json").read_text())
    img = cv2.imread(str(refs / f"{a.stem}_work.jpg"))
    for k, ang in enumerate(a.add_ray or []):
        # a line the detector missed, given by its angle around the vanishing point (read off the overlay);
        # calib.refine() then snaps it to its own paint like any other chosen line
        mask, _ = calib.paint_mask(img, det.get("boxes", []))
        det["rays"].append({"id": 100 + k, "alpha_deg": float(ang), "support": 0.0, "paint_share": 0.0,
                            "n_runs": 0, "runs": [], "points": [], "manual": True})
    chosen = [int(v) for v in a.lines.split(",")]
    kinds = a.kinds.split(",") if a.kinds else None
    ref_pair = tuple(int(v) for v in a.ref_pair.split(",")) if a.ref_pair else None
    det = calib.refine(img, det, chosen)
    cv2.imwrite(str(out / f"{a.stem}_refined.jpg"), calib.draw_detection(img, det), [cv2.IMWRITE_JPEG_QUALITY, 90])
    cal = calib.fit(det, chosen, (img.shape[1], img.shape[0]), kinds=kinds, ref_pair=ref_pair,
                    f_prior=a.f_prior, f_sigma=a.f_sigma, p_prior=a.p_prior, p_sigma=a.p_sigma,
                    use_dashes=a.dashes, h_prior=a.h_prior, h_sigma=a.h_sigma)
    cal["dash_measured"] = calib.measure_dashes(cal, det)
    cal["stem"] = a.stem
    (out / f"{a.stem}_calib.json").write_text(json.dumps(cal, indent=1) + "\n")
    cv2.imwrite(str(out / f"{a.stem}_fit.jpg"), calib.draw_fit(img, cal), [cv2.IMWRITE_JPEG_QUALITY, 90])
    c = cal["camera"]
    print(f"{a.stem}: height {c['height_m']:.2f} m, f {c['f']:.0f} px (hfov {c['hfov_deg']:.1f}), pitch "
          f"{c['theta_deg']:.1f}, yaw {c['psi_deg']:.1f}, roll {c['phi_deg']:.2f}; spacings {cal['spacings']}; "
          f"dashes measured {cal['dash_measured']['length']} m long, gaps {cal['dash_measured']['gap']} m "
          f"(n {cal['dash_measured']['n_dashes']}/{cal['dash_measured']['n_gaps']}); residual {cal['residual_px']}")


# Which fitted view calibrates which recording. A recording is either FITTED on its own lane paint (lines-only,
# focal length from the lens: tools/corridor.py calib-fit) or carried over ("via") from a fitted recording of the
# same footbridge through the homography between the two reference views (same spot, camera turned: exact for the
# road plane). mid_line = index (into the fit's lines) of the carriageway's middle lane line: the corridor's centre
# line is put there. Footbridge positions are the OSM bridges' distance along the corridor way
# (surveillance/corridor/osm.py); Kurmitola's (1857.7 m, the bridge by Kurmitola General Hospital and the
# Cantonment station bus stop) is the assistant's reading of the view, to be confirmed by the team.
CALIB_PLAN = {
    "kuril": {"bridge_osm": 1091647739, "s": 937.6, "recordings": {
        "A001_12111229_C004": {"fit": True, "mid_line": 1},
        "A001_12111226_C002": {"fit": True, "mid_line": 1},      # aimed further up the road: its own fit
        "A001_12111244_C005": {"via": "A001_12111229_C004"}}},
    "shewra": {"bridge_osm": 1195539496, "s": 1491.1, "recordings": {
        "A001_12111225_C001": {"fit": True, "mid_line": 2},
        "A001_12111236_C003": {"via": "A001_12111225_C001"}}},   # zoomed in about 2.2x
    "kurmitola": {"bridge_osm": 1304659458, "s": 1857.7, "recordings": {
        "20261211_122716": {"fit": True, "mid_line": 1},
        "20261211_123742": {"via": "20261211_122716"}}},
}
SITE_CALIB = ROOT / "surveillance/corridor/sites/airport_rd_20261211_calib.json"


def _draw_ground(img, Hg, lines, y_max=150.0, grid=10.0):
    """Lane lines (X = const) and a grid every `grid` m drawn through a picture->ground homography."""
    import cv2
    import numpy as np
    Hg = np.asarray(Hg, float)
    Gi = np.linalg.inv(Hg)
    # a homography's overall sign is arbitrary: "in front of the camera" is the sign a known road point gets
    # (the middle of the picture's bottom edge)
    g0 = Hg @ np.array([img.shape[1] / 2.0, img.shape[0] - 1.0, 1.0])
    sgn = np.sign((Gi @ (g0 / g0[2]))[2]) or 1.0
    def proj(X, Y):
        P = np.stack([np.asarray(X, float), np.asarray(Y, float), np.ones(len(X))], 1) @ Gi.T
        ok = P[:, 2] * sgn > 1e-9
        return P[ok, :2] / P[ok, 2:3]
    xs = [ln["X"] for ln in lines]
    lo, hi = min(xs) - 5.5, max(xs) + 5.5
    out = img.copy()
    for yv in np.arange(0.0, y_max + 1e-6, grid):
        p = proj(np.linspace(lo, hi, 40), np.full(40, yv))
        if len(p) > 1:
            cv2.polylines(out, [p.astype(np.int32).reshape(-1, 1, 2)], False, (60, 60, 60), 1, cv2.LINE_AA)
            q = p[-1].astype(int)
            cv2.putText(out, f"{int(yv)} m", (int(q[0]) - 40, int(q[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
    ys = np.linspace(0.0, y_max, 300)
    for ln in lines:
        p = proj(np.full(len(ys), ln["X"]), ys)
        if len(p) > 1:
            cv2.polylines(out, [p.astype(np.int32).reshape(-1, 1, 2)], False, (0, 215, 255), 2, cv2.LINE_AA)
    return out


def cmd_calib_finalize(a):
    """Writes the site calibration (every recording: picture -> road homography, lane lines, place on the corridor)
    and an overlay per recording for the team to check."""
    import cv2
    import numpy as np
    from surveillance.corridor import calib
    cdir = Path(a.calib)
    refs = json.loads((Path(a.refs) / "refs.json").read_text())
    out = {"site": "airport_rd_20261211", "units": "ground metres: X across (right of travel), Y along (away from "
           "the camera), origin under the camera; picture = WORK pixels of the recording's reference view",
           "lane_w_assumed": calib.LANE_W, "corridor_way": 24944538, "recordings": {}, "cameras": {}}
    for cam_id, plan in CALIB_PLAN.items():
        out["cameras"][cam_id] = {"s": plan["s"], "bridge_osm": plan["bridge_osm"], "fits": {}}
        for stem, how in plan["recordings"].items():
            master = stem if how.get("fit") else how["via"]
            m = json.loads((cdir / f"{master}_calib.json").read_text())
            mid = plan["recordings"][master]["mid_line"]
            Hm = np.asarray(m["H_img_to_ground"], float)
            if how.get("fit"):
                H, via = Hm, None
                out["cameras"][cam_id]["fits"][stem] = {
                    "camera": m["camera"], "lines": m["lines"], "spacings": m["spacings"],
                    "dash_measured": {k: m.get("dash_measured", {}).get(k) for k in ("length", "gap", "period")},
                    "residual_px": m["residual_px"], "priors": m.get("priors")}
            else:
                t = json.loads((cdir / f"{stem}_to_{master}.json").read_text())
                H = Hm @ np.asarray(t["H"], float)
                via = {"to": master, "inliers": t["inliers"], "rms_px": round(t["rms"], 3)}
            H = H / H[2, 2]
            out["recordings"][stem] = {"camera": cam_id, "f_ref": refs[stem]["f_ref"],
                                       "work_size": refs[stem]["work_size"], "scale": refs[stem]["scale"],
                                       "H_img_to_ground": H.round(12).tolist(), "via": via, "calibrated_on": master,
                                       "lines": m["lines"], "x_mid": m["lines"][mid]["X"]}
            img = cv2.imread(str(Path(a.refs) / f"{stem}_work.jpg"))
            vis = _draw_ground(img, H, m["lines"])
            txt = f"{cam_id} {stem}" + (f" (via {master})" if via else " (fitted)")
            cv2.putText(vis, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(cdir / f"{stem}_final.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out["cameras"].items():
        for stem, ft in v["fits"].items():
            print(f"{k:9} {stem}: height {ft['camera']['height_m']:.2f} m, pitch {ft['camera']['theta_deg']:.1f}, "
                  f"lanes {ft['spacings']}, dash period {ft['dash_measured'].get('period')}, s {v['s']} m")
    print("wrote", a.out)


def _plate_for(plates, tids):
    """The most confident plate read among a joined vehicle's tracker ids (OCR v4, the plate stage's `final`)."""
    best = None
    for t in tids:
        f = (plates.get(str(t)) or {}).get("final") or {}
        if f.get("text") and (best is None or f.get("confidence", 0) > best["confidence"]):
            best = {"text": f["text"], "confidence": round(float(f.get("confidence", 0)), 3),
                    "status": f.get("status"), "tid": int(t), "image": f.get("image")}
    return best


def _load_paths(a):
    """(recs, cal, scene, packs, cameras): every recording's vehicle paths on this carriageway, fragments joined,
    plates attached. Shared by build and eval."""
    import numpy as np
    from surveillance.corridor import site, trajectories as TR
    recs = site.load(a.data)
    cal = json.loads(Path(a.calib_file).read_text())
    scene = json.loads(Path(a.scene).read_text())
    packs = {}
    for d in a.packs:
        for sub in sorted(Path(d).iterdir()):
            if (sub / "meta.json").exists():
                if not getattr(a, "partial", False) and not (sub / ".harvest_done").exists():
                    print(f"skipping {sub.name}: its harvest has not finished (--partial to use it anyway)")
                    continue
                packs[sub.name] = sub
    cameras = {c["id"]: [] for c in site.CAMERAS}
    for cam in cameras:
        for r in recs[cam]:
            pk = packs.get(r.stem)
            if pk is None or r.stem not in cal["recordings"]:
                continue
            cr = cal["recordings"][r.stem]
            rz = pk / "corridor" / "reid.npz"
            ti = pk / "corridor" / "track_info.json"
            reid = dict(np.load(rz)) if rz.exists() else None
            info = json.loads(ti.read_text()) if ti.exists() else None
            paths = TR.build(pk, cr, cal["cameras"][cam]["s"], cr["x_mid"], r.frame_t, reid, info)
            paths = TR.join_fragments(TR.merge_duplicates(paths))
            pj = pk / "plates" / "plates.json"
            plates = json.loads(pj.read_text()) if pj.exists() else {}
            for p in paths:
                p["stem"] = r.stem
                pl = _plate_for(plates, p.get("tids", [p["tid"]]))
                if pl:
                    p["plate"] = pl
            cameras[cam].extend(paths)
            print(f"{cam:9} {r.stem}: {len(paths)} vehicles on this carriageway")
    return recs, cal, scene, packs, cameras


def _reid_post(a, cameras):
    """Each recording's mean ReID vector subtracted, then a mild whitening (256 dims, half strength) before matching (docs/REID_DHAKA.md: what a camera's light and
    angle add to all its vehicles says nothing about which is which). After duplicate merging and joining, which
    keep the raw vectors. --raw-reid turns it off."""
    if getattr(a, "raw_reid", False):
        return {"applied": False, "reason": "--raw-reid"}
    from surveillance.corridor import reid_post as RP
    res = RP.postprocess(cameras, whiten=True, dim=256, shrink=0.5)   # chosen on the team's labels + plates, 2026-12-11
    print("reid vectors:", json.dumps(res))
    return res


def cmd_build(a):
    """Packed GPU results (or local caches) -> paths -> one id per vehicle across cameras -> the 3D page's files."""
    from surveillance.corridor import export as EX, match as MT
    recs, cal, scene, packs, cameras = _load_paths(a)
    post = _reid_post(a, cameras)
    params = MT.fit_costs(MT.plate_pairs(cameras)) if not a.no_fit else None
    print("matching costs:", json.dumps(params) if params else "defaults (too few plate-confirmed pairs to fit)")
    links = MT.link(cameras, use_plates=not a.no_plates, params=params)
    st = EX.write(a.out, scene, cal, recs, packs, cameras, links)
    st["matching"]["costs"] = params or {k: v for k, v in MT.DEFAULTS.items()}
    st["matching"]["reid_post"] = post
    (Path(a.out) / "stats.json").write_text(json.dumps(st, separators=(",", ":")))
    (Path(a.out) / "links.json").write_text(json.dumps(links, default=float) + "\n")
    print(json.dumps(st["matching"]), json.dumps({k: {kk: v[kk] for kk in ("n", "travel_s", "kmh")}
                                                  for k, v in st["journeys"].items()}))


def cmd_eval(a):
    """Accuracy of the cross-camera matching: plates as ground truth (matching run WITHOUT plates), the by-eye check
    page (view/check.html, from the published matches) and, with --answers, the score of the team's answers."""
    from surveillance.corridor import evaluate as EV, match as MT
    view = Path(a.out)
    if a.answers:
        res = EV.score_answers(json.loads(Path(a.answers).read_text()))
        (view / "accuracy_by_eye.json").write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps(res, indent=1))
        return
    recs, cal, scene, packs, cameras = _load_paths(a)
    _reid_post(a, cameras)
    # untuned defaults, then 2-fold: costs fitted on plate pairs of one half of the timeline, scored on the other
    res = {"defaults": EV.plate_check(cameras, MT.link(cameras, use_plates=False, log=lambda *x: None))}
    allp = MT.plate_pairs(cameras)
    times = sorted(p[0]["t1"] for p in allp if p[2])
    if len(times) >= 20:
        cut = times[len(times) // 2]
        for name, fit_rng, test_rng in (("fold1", (-1, cut), (cut, 1e9)), ("fold2", (cut, 1e9), (-1, cut))):
            params = MT.fit_costs(MT.plate_pairs(cameras, t_range=fit_rng), min_pos=10)
            links = MT.link(cameras, use_plates=False, params=params, log=lambda *x: None)
            # score only links whose first sighting falls in the test half
            test_links = [l for l in links if test_rng[0] <= cameras[l["from"]][l["a"]]["t1"] < test_rng[1]]
            res[name] = {"fitted_on_exit_times": fit_rng, "scored_on": test_rng, "costs": params,
                         "scores": EV.plate_check(cameras, test_links, t_range=test_rng)}
    (view / "accuracy_plates.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps(res, indent=1, default=float))
    vj = view / "vehicles.json"
    if vj.exists():
        n = EV.check_page(view, json.loads(vj.read_text())["vehicles"], n=a.n)
        print(f"by-eye check page with {n} vehicles: {view / 'check.html'} (served at /data/check.html by `serve`)")


def _handler(view, render=None):
    """The request handler of the local page server: web/ at /static/, the built data at /data/, Range requests
    (the browser needs them to seek in the videos), the Google key from the git-ignored mapAPI file at
    /data/google.json, and, when `render` is a dict, the POST endpoints the page's render mode sends frames to."""
    import http.server
    import mimetypes
    import os
    import re
    import subprocess
    web = (ROOT / "web").resolve()
    data = Path(view).resolve()
    mimetypes.add_type("text/javascript", ".js")
    mimetypes.add_type("image/webp", ".webp")
    mimetypes.add_type("application/wasm", ".wasm")

    class H(http.server.SimpleHTTPRequestHandler):
        def translate_path(self, path):
            path = path.split("?", 1)[0].split("#", 1)[0]
            if path in ("/", "/index.html", "/corridor"):
                return str(web / "corridor.html")
            for prefix, base in (("/static/", web), ("/data/", data)):
                if path.startswith(prefix):
                    p = (base / path[len(prefix):]).resolve()
                    return str(p) if str(p).startswith(str(base)) else str(base / "__nope__")
            return str(web / "__nope__")

        def end_headers(self):
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Accept-Ranges", "bytes")
            super().end_headers()

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if render is None:
                return self.send_error(404)
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else b""
            path = self.path.split("?", 1)[0]
            if path == "/render/start":
                cfg = json.loads(body or b"{}")
                render["cfg"] = cfg
                render["proc"] = subprocess.Popen(
                    ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "image2pipe", "-framerate", str(cfg["fps"]),
                     "-c:v", "mjpeg", "-i", "-", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                     "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                     "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(render["out"])], stdin=subprocess.PIPE)
                render["frames"] = 0
            elif path == "/render/frame" and render.get("proc"):
                render["proc"].stdin.write(body)
                render["frames"] += 1
                render["last"] = time.time()
                if render["frames"] % 60 == 0:
                    print(f"  {render['frames']}/{render['cfg']['n']} frames", flush=True)
            elif path == "/render/done" and render.get("proc"):
                render["proc"].stdin.close()
                render["rc"] = render["proc"].wait()
                render["done"].set()
            else:
                return self.send_error(400)
            self._json({"ok": True})

        def do_GET(self):
            if self.path.split("?", 1)[0] == "/data/google.json":
                # the Google 3D view's key, read from the repo's git-ignored mapAPI file on each request; this server
                # listens on 127.0.0.1 only, and the key should be restricted to localhost and trafficbd.me anyway
                keyf = ROOT / "mapAPI"
                return self._json({"key": keyf.read_text().strip() if keyf.exists() else None})
            rng = self.headers.get("Range")
            path = self.translate_path(self.path)
            if not rng or not os.path.isfile(path):
                return super().do_GET()
            m = re.match(r"bytes=(\d*)-(\d*)", rng)
            size = os.path.getsize(path)
            start = int(m.group(1)) if m and m.group(1) else 0
            end = int(m.group(2)) if m and m.group(2) else size - 1
            end = min(end, size - 1)
            if start > end:
                self.send_error(416)
                return
            self.send_response(206)
            self.send_header("Content-Type", mimetypes.guess_type(path)[0] or "application/octet-stream")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            with open(path, "rb") as fh:
                fh.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = fh.read(min(1 << 20, left))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    left -= len(chunk)

        def log_message(self, *args):
            pass

    return H


def cmd_compare(a):
    """Calibration check for people: for each camera, the 3D page seen through that camera (calibrated pose) blended
    over the real frame at the same moment. Lane lines, kerb and vehicles should fall on their real counterparts.
    Writes <out>/<camera>.jpg (real | 3D | blend)."""
    import http.server
    import shutil
    import subprocess
    import threading
    import cv2
    import numpy as np
    from surveillance.corridor import site
    from surveillance.fieldtest.video import VideoReader
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = site.load(a.data)
    scene = json.loads((Path(a.view) / "scene.json").read_text())
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _handler(a.view))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    try:
        for cam in scene["cameras"]:
            if a.only and cam["id"] not in a.only.split(","):
                continue
            rec_meta = next((r for r in cam["recordings"] if r.get("video") and r.get("pose", {}).get("exact")), None)
            if rec_meta is None:
                continue
            rec = next(r for r in recs[cam["id"]] if r.stem == rec_meta["stem"])
            t = a.t if a.t is not None else (rec_meta["video"]["t_first"] + rec_meta["video"]["t_last"]) / 2
            f = rec.frame_at(t)
            with VideoReader(str(rec.path)) as vr:
                real = vr.read_at(f)
            h = 720
            w = int(round(real.shape[1] * h / real.shape[0]))
            real = cv2.resize(real, (w, h), interpolation=cv2.INTER_AREA)
            shot = out / f"_{cam['id']}_3d.png"
            url = (f"http://127.0.0.1:{port}/?shot=1&clean=1&mode=camera&cam={cam['id']}&t={t:.3f}&theme=day"
                   f"&w={w}&h={h}")
            subprocess.run([chrome, "--headless=new", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                            "--ignore-gpu-blocklist", "--hide-scrollbars", f"--window-size={w},{h}",
                            "--virtual-time-budget=30000", f"--user-data-dir={out / '.chrome'}",
                            f"--screenshot={shot}", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=240)
            r3d = cv2.resize(cv2.imread(str(shot)), (w, h))
            blend = cv2.addWeighted(real, 0.55, r3d, 0.45, 0)
            sheet = np.hstack([real, r3d, blend])
            label = f"{cam['name']} {rec.stem} at {site.dhaka(t).strftime('%H:%M:%S')}: real | 3D through the calibrated camera | both"
            cv2.putText(sheet, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(sheet, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(out / f"{cam['id']}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
            shot.unlink(missing_ok=True)
            print(f"{cam['id']}: {out / (cam['id'] + '.jpg')}")
    finally:
        srv.shutdown()


def cmd_serve(a):
    """The 3D page on this laptop: http://localhost:PORT/ (web/ is served at /static/, the built data at /data/)."""
    import http.server
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), _handler(a.view))
    print(f"corridor 3D page: http://localhost:{a.port}/  (data from {Path(a.view).resolve()}; Ctrl+C stops)", flush=True)
    srv.serve_forever()


def cmd_render(a):
    """An MP4 of the 3D page, frame by frame in headless Chrome (the clock steps 1/fps per frame, so a slow machine
    renders slowly but never skips). --select auto follows the vehicle seen by all three cameras for longest."""
    import http.server
    import shutil
    import subprocess
    import threading
    view = Path(a.view)
    sel, t0, t1 = a.select, a.t0, a.t1
    if sel == "auto" or (t0 is None and sel):
        vs = json.loads((view / "vehicles.json").read_text())["vehicles"]
        three = [v for v in vs if len(v["seen"]) == 3] or [v for v in vs if len(v["seen"]) == 2]
        v = max(three, key=lambda v: (v.get("plate") is not None, v["t1"] - v["t0"])) if sel == "auto" else \
            next(v for v in vs if str(v["id"]) == str(sel))
        sel = str(v["id"])
        t0 = v["t0"] - 2.0 if t0 is None else t0
        t1 = v["t1"] + 2.0 if t1 is None else t1
    t1 = min(t1, t0 + a.max_seconds)
    render = {"out": Path(a.out).resolve(), "done": threading.Event(), "last": time.time()}
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _handler(view, render))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    w, h = (int(x) for x in a.size.split("x"))
    q = f"render=1&t0={t0:.3f}&t1={t1:.3f}&fps={a.fps}&mode={a.mode}&theme={a.theme}&t={t0:.3f}&w={w}&h={h}"
    if sel:
        q += f"&select={sel}"
    if a.google:
        q += "&google=1"
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    prof = Path(a.out).resolve().parent / ".render-chrome"
    cmd = [chrome, "--headless=new", "--hide-scrollbars", f"--window-size={w},{h + 200}", "--force-device-scale-factor=1",
           f"--user-data-dir={prof}", "--autoplay-policy=no-user-gesture-required",
           f"http://127.0.0.1:{port}/?{q}"]
    if not a.gpu:
        cmd[1:1] = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
    n = int(round((t1 - t0) * a.fps))
    print(f"rendering {n} frames ({t1 - t0:.1f} s at {a.fps} fps, {w}x{h}, mode {a.mode}, vehicle {sel}) -> {a.out}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        while not render["done"].wait(5):
            if time.time() - render["last"] > a.stall and render.get("frames", 0) > 0:
                raise SystemExit(f"render stalled after {render.get('frames')} frames")
            if proc.poll() is not None:
                raise SystemExit("headless Chrome exited before the render finished")
    finally:
        proc.terminate()
        srv.shutdown()
    if render.get("rc"):
        raise SystemExit(f"ffmpeg failed (exit {render['rc']}): no video written")
    print(f"wrote {a.out} ({render.get('frames')} frames)")


def cmd_fetch(a):
    """The manifest's recordings from the shared Drive folder (gdown lists it, then fetches file by file), each
    checked against its byte count. Files already complete are kept. Exit 2 if any is missing or incomplete."""
    import gdown
    man = json.loads(Path(a.manifest).read_text())
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    listing = gdown.download_folder(id=a.folder or man["drive_folder"], skip_download=True, quiet=True,
                                    output=str(dest) + "/")
    ids = {f.path: f.id for f in listing}
    bad = []
    for rel, size in man["files"].items():
        out = dest / rel
        if out.exists() and out.stat().st_size == size:
            print(f"have {rel}", flush=True)
            continue
        if rel not in ids:
            print(f"NOT ON DRIVE (yet?): {rel}", flush=True)
            bad.append(rel)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for attempt in range(1, 4):
            try:
                gdown.download(id=ids[rel], output=str(out), quiet=True, resume=True)
            except Exception as e:          # Drive's "too many users" page, a dropped connection, ...
                print(f"  {rel}: attempt {attempt} failed: {type(e).__name__}: {e}", flush=True)
            if out.exists() and out.stat().st_size == size:
                break
            time.sleep(10 * attempt)
        got = out.stat().st_size if out.exists() else 0
        if got == size:
            print(f"got  {rel}: {size / 1e9:.2f} GB in {time.time() - t0:.0f} s", flush=True)
        else:
            print(f"INCOMPLETE {rel}: {got} of {size} bytes", flush=True)
            bad.append(rel)
    return 2 if bad else 0


def cmd_harvest(a):
    from surveillance.corridor.consumer import CorridorHarvester
    from surveillance.fieldtest import harvest as H
    consumers = []
    if not a.no_plates:
        from surveillance.fieldtest.plates import PlateHarvester
        consumers.append(PlateHarvester())
    consumers.append(CorridorHarvester(ref_dir=a.refs, proxy=not a.no_proxy))
    res = H.harvest(a.video, a.out, model=a.model, imgsz=a.imgsz, step=a.step, start=a.start, stop=a.stop,
                    device=a.device, consumers=consumers)
    print(json.dumps({k: v for k, v in res.items() if k != "meta"}, indent=1, default=str))
    return 1 if res.get("errors") else 0


VERIWILD_WEIGHTS = DEFAULT_DATA / "corridor" / "reid_lab" / "candidates" / "reid_veriwild_bot_r50ibn_256.pth"


def reid_weights(choice):
    """--weights: 'auto' (the VERI-Wild network when its converted file is here, else the team's), 'veriwild',
    'team', or a path. The VERI-Wild file stays in the git-ignored dataset folder: research-only training data, and
    the website never runs it (deploy/push.sh does not copy dataset11december/)."""
    if choice == "team":
        return None
    if choice == "veriwild" or (choice == "auto" and VERIWILD_WEIGHTS.is_file()):
        if not VERIWILD_WEIGHTS.is_file():
            raise SystemExit(f"{VERIWILD_WEIGHTS} missing: run tools/reid_lab.py convert-fastreid first")
        return str(VERIWILD_WEIGHTS)
    if choice == "auto":
        print("ReID: the VERI-Wild file is not here; using the team's network")
        return None
    return choice


def cmd_embed(a):
    from surveillance.corridor import embedding
    embedding.run(a.out, device=a.device, batch=a.batch, weights=reid_weights(a.weights))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("refs", help="pick every recording's reference view (laptop)")
    s.add_argument("--data", default=str(DEFAULT_DATA))
    s.add_argument("--refs", default=str(DEFAULT_REFS))
    s.add_argument("--samples", type=int, default=24)
    s.add_argument("--only", default=None, help="comma list of recording stems")
    s.set_defaults(fn=cmd_refs)
    s = sub.add_parser("calib-detect", help="lane paint -> numbered candidate lines on each reference view (laptop)")
    s.add_argument("--refs", default=str(DEFAULT_REFS))
    s.add_argument("--calib", default=str(CALIB_DIR))
    s.add_argument("--model", default=str(ROOT / "bd_vehicles_best.pt"))
    s.add_argument("--only", default=None)
    s.set_defaults(fn=cmd_calib_detect)
    s = sub.add_parser("calib-fit", help="fit the camera to the chosen lines of one reference view (laptop)")
    s.add_argument("--stem", required=True)
    s.add_argument("--lines", required=True, help="ray ids of this carriageway's lines, left to right")
    s.add_argument("--kinds", default=None, help="dash/solid per line (default: from the paint share)")
    s.add_argument("--ref-pair", default=None, help="indices into --lines of two neighbours LANE_W apart")
    s.add_argument("--f-prior", type=float, default=None, help="focal length, work px (lens / vertical structures)")
    s.add_argument("--f-sigma", type=float, default=0.05)
    s.add_argument("--p-prior", type=float, default=None, help="dash period (m) measured on another view")
    s.add_argument("--p-sigma", type=float, default=0.02)
    s.add_argument("--dashes", action="store_true", help="also fit dash ends (can lock onto a wrong pairing)")
    s.add_argument("--add-ray", type=float, action="append", help="angle (deg) of a line the detector missed; "
                   "it gets id 100, 101, ... in the order given")
    s.add_argument("--h-prior", type=float, default=None, help="camera height (m) from another recording, same bridge")
    s.add_argument("--h-sigma", type=float, default=0.03)
    s.add_argument("--refs", default=str(DEFAULT_REFS))
    s.add_argument("--calib", default=str(CALIB_DIR))
    s.set_defaults(fn=cmd_calib_fit)
    s = sub.add_parser("calib-finalize", help="site calibration file + an overlay per recording (laptop)")
    s.add_argument("--refs", default=str(DEFAULT_REFS))
    s.add_argument("--calib", default=str(CALIB_DIR))
    s.add_argument("--out", default=str(SITE_CALIB))
    s.set_defaults(fn=cmd_calib_finalize)
    s = sub.add_parser("build", help="paths, cross-camera ids and the 3D page's data from the GPU results (laptop)")
    s.add_argument("--packs", nargs="+", default=[str(DEFAULT_DATA / "corridor" / "results")],
                   help="folders holding one <stem>/ result folder per recording")
    s.add_argument("--data", default=str(DEFAULT_DATA))
    s.add_argument("--calib-file", default=str(SITE_CALIB))
    s.add_argument("--scene", default=str(DEFAULT_DATA / "corridor" / "scene" / "osm_scene.json"))
    s.add_argument("--out", default=str(DEFAULT_DATA / "corridor" / "view"))
    s.add_argument("--no-plates", action="store_true", help="match without plate evidence (for the accuracy check)")
    s.add_argument("--no-fit", action="store_true", help="keep the default costs (do not fit them on plate pairs)")
    s.add_argument("--partial", action="store_true", help="also use recordings whose harvest has not finished")
    s.add_argument("--raw-reid", action="store_true", help="match on the raw ReID vectors (no per-recording centring)")
    s.set_defaults(fn=cmd_build)
    s = sub.add_parser("eval", help="matching accuracy: plates as truth, a by-eye check page, scoring answers")
    s.add_argument("--packs", nargs="+", default=[str(DEFAULT_DATA / "corridor" / "results")])
    s.add_argument("--data", default=str(DEFAULT_DATA))
    s.add_argument("--calib-file", default=str(SITE_CALIB))
    s.add_argument("--scene", default=str(DEFAULT_DATA / "corridor" / "scene" / "osm_scene.json"))
    s.add_argument("--out", default=str(DEFAULT_DATA / "corridor" / "view"))
    s.add_argument("--n", type=int, default=50, help="vehicles on the by-eye check page")
    s.add_argument("--answers", default=None, help="the JSON the check page downloads: score it")
    s.add_argument("--partial", action="store_true", help="also use recordings whose harvest has not finished")
    s.add_argument("--raw-reid", action="store_true", help="match on the raw ReID vectors (no per-recording centring)")
    s.set_defaults(fn=cmd_eval)
    s = sub.add_parser("render", help="an MP4 of the 3D page (headless Chrome, frame by frame)")
    s.add_argument("--view", default=str(DEFAULT_DATA / "corridor" / "view"))
    s.add_argument("--out", default=str(DEFAULT_DATA / "corridor" / "corridor.mp4"))
    s.add_argument("--select", default="auto", help="vehicle id to follow, 'auto', or '' for none")
    s.add_argument("--t0", type=float, default=None)
    s.add_argument("--t1", type=float, default=None)
    s.add_argument("--max-seconds", type=float, default=90.0)
    s.add_argument("--fps", type=int, default=30)
    s.add_argument("--size", default="1920x1080")
    s.add_argument("--mode", default="follow", choices=["follow", "overview", "camera"])
    s.add_argument("--theme", default="night", choices=["night", "day"])
    s.add_argument("--google", action="store_true", help="Google 3D background (streamed; check Google's terms for videos)")
    s.add_argument("--gpu", action="store_true", help="let Chrome use the graphics card instead of software rendering (on the GTX 1650 laptop headless Chrome stalled before the first frame with it: leave it off there)")
    s.add_argument("--stall", type=float, default=180.0)
    s.set_defaults(fn=cmd_render)
    s = sub.add_parser("compare", help="each camera's real frame next to and blended with its calibrated 3D view")
    s.add_argument("--view", default=str(DEFAULT_DATA / "corridor" / "view"))
    s.add_argument("--data", default=str(DEFAULT_DATA))
    s.add_argument("--out", default=str(DEFAULT_DATA / "corridor" / "compare"))
    s.add_argument("--t", type=float, default=None, help="timeline second (default: the middle of each video)")
    s.add_argument("--only", default=None)
    s.set_defaults(fn=cmd_compare)
    s = sub.add_parser("serve", help="the 3D page on this laptop (Range-capable static server)")
    s.add_argument("--view", default=str(DEFAULT_DATA / "corridor" / "view"))
    s.add_argument("--port", type=int, default=8765)
    s.set_defaults(fn=cmd_serve)
    s = sub.add_parser("fetch", help="download the manifest's recordings from the shared Drive folder (GPU pod)")
    s.add_argument("--manifest", default=str(ROOT / "surveillance/corridor/sites/airport_rd_20261211_manifest.json"))
    s.add_argument("--folder", default=None, help="Drive folder id (default: the manifest's)")
    s.add_argument("--dest", required=True)
    s.set_defaults(fn=cmd_fetch)
    s = sub.add_parser("harvest", help="detection + tracks + plates + corridor consumer, one decode pass (GPU pod)")
    s.add_argument("--video", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--model", default=str(ROOT / "bd_vehicles_best.pt"))
    s.add_argument("--imgsz", type=int, default=1920)
    s.add_argument("--step", type=int, default=1)
    s.add_argument("--start", type=int, default=0)
    s.add_argument("--stop", type=int, default=None)
    s.add_argument("--device", default=None)
    s.add_argument("--refs", default=None, help="folder with <stem>.png reference views (from `refs`)")
    s.add_argument("--no-plates", action="store_true")
    s.add_argument("--no-proxy", action="store_true")
    s.set_defaults(fn=cmd_harvest)
    s = sub.add_parser("embed", help="ReID vector, colour and thumbnails per track (GPU pod)")
    s.add_argument("--out", required=True)
    s.add_argument("--device", default=None)
    s.add_argument("--batch", type=int, default=64)
    s.add_argument("--weights", default="auto", help="auto | veriwild | team | <path> (see reid_weights)")
    s.set_defaults(fn=cmd_embed)
    a = p.parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
