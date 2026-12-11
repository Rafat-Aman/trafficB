"""The 2026-12-11 New Airport Road corridor: cameras, recordings and the shared clock.

Three footbridge cameras look along the south-west-bound carriageway (OSM way 24944538); vehicles pass Kuril first,
then Shewra, then Kurmitola. The recordings were time-matched by the tables in <data>/time_matched/ (README.md
there): every original frame has a position on one shared timeline that starts at 12:25:05 Dhaka time (UTC+6).

    timeline.csv  recording and gap boundaries per camera
    frames.csv    source frame (0-based, display order) -> timeline seconds and Dhaka time, for every frame

Frame numbers in frames.csv are the file's frames in presentation order, the same numbering the field-test video
reader uses (surveillance/fieldtest/video.py), so a track cache's `f` looks up directly.
"""

import csv
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

SITE_ID = "airport_rd_20261211"
TITLE = "New Airport Road: Kuril - Shewra - Kurmitola, 11 Dec 2026"
DHAKA = timezone(timedelta(hours=6))
TIMELINE_START = datetime(2026, 12, 11, 12, 25, 5, tzinfo=DHAKA)
OSM_WAY = 24944538                 # the carriageway all three cameras look along (one-way, 4 lanes, 60 km/h)
CAMERAS = (                        # in the order vehicles pass them
    {"id": "kuril", "name": "Kuril", "dir": "kuril"},
    {"id": "shewra", "name": "Shewra", "dir": "shewra"},
    {"id": "kurmitola", "name": "Kurmitola", "dir": "kurmitola"},
)


@dataclass
class Recording:
    camera: str            # camera id
    stem: str              # file name without extension (also the cache folder name)
    path: Path             # the original file
    t_start: float         # timeline seconds of its first frame
    t_end: float
    frame_t: np.ndarray = field(default=None, repr=False)   # timeline seconds of every frame (index = frame number)

    def timeline(self, f):
        """Timeline seconds of frame number(s) f (float allowed: interpolated)."""
        return np.interp(f, np.arange(len(self.frame_t)), self.frame_t)

    def frame_at(self, t):
        """Nearest frame number at timeline second t (None outside the recording)."""
        if t < self.frame_t[0] - 0.05 or t > self.frame_t[-1] + 0.05:
            return None
        return int(np.clip(np.searchsorted(self.frame_t, t), 0, len(self.frame_t) - 1))


def dhaka(t):
    """Timeline seconds -> Dhaka wall clock (datetime, UTC+6)."""
    return TIMELINE_START + timedelta(seconds=float(t))


def load(data_dir, with_frames=True):
    """{camera id: [Recording, ...]} from the time_matched tables, recordings in time order."""
    data_dir = Path(data_dir)
    tm = data_dir / "time_matched"
    loc = {c["name"]: c for c in CAMERAS}
    recs = {c["id"]: [] for c in CAMERAS}
    by_stem = {}
    with open(tm / "timeline.csv") as fh:
        for row in csv.DictReader(fh):
            if row["coverage"] != "video":
                continue
            cam = loc[row["location"]]
            name = Path(row["video"]).name
            path = data_dir / cam["dir"] / name
            r = Recording(cam["id"], Path(name).stem, path, float(row["timeline_start_s"]), float(row["timeline_end_s"]))
            recs[cam["id"]].append(r)
            by_stem[r.stem] = r
    if with_frames:
        acc = {s: [] for s in by_stem}
        with open(tm / "frames.csv") as fh:
            for row in csv.DictReader(fh):
                s = Path(row["video"]).stem
                if s in acc:
                    acc[s].append((int(row["source_frame_0based"]), float(row["timeline_pts_s"])))
        for s, lst in acc.items():
            lst.sort()
            if [f for f, _ in lst] != list(range(len(lst))):
                raise ValueError(f"frames.csv: frame numbers of {s} are not 0..n-1")
            by_stem[s].frame_t = np.array([t for _, t in lst], np.float64)
    for lst in recs.values():
        lst.sort(key=lambda r: r.t_start)
    return recs


def all_recordings(recs):
    return [r for c in CAMERAS for r in recs[c["id"]]]
