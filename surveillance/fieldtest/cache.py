"""The track cache: what one harvest pass leaves on disk and every later stage reads. This file is the contract.

A cache directory holds:

  meta.json     {"video": str, "width": int, "height": int, "fps": float, "n_frames": int, "rotation": int,
                 "step": int, "det_imgsz": int, "tracker": str, "reid": bool, "model": str, "names": [class names],
                 "n_processed": int, "f0": int, "f1": int, "version": 1, "decoder": "cuda"|"ffmpeg"|"cv2"}
                "decoder" (added later, optional: absent in older caches) is the video decoder that produced the frames;
                it changes no number in the cache beyond a few grey levels of pixel noise in what consumers saw.
                width/height are the DISPLAY size (what a person sees, after the phone's rotation tag). Every box
                coordinate, everywhere, is in full-resolution display pixels. f0/f1 are the first/last processed frame.
  tracks.jsonl  one JSON object per processed frame, in frame order:
                {"f": int, "t": float, "objs": [[tid, "ClassName", conf, x1, y1, x2, y2], ...]}
                f is the 0-based frame index in the video file, t = f / fps seconds, coordinates are rounded to
                1 decimal, and a frame with no vehicles still gets a line with "objs": [].

Other stages write their own files next to these, in their own sub-folder (<cache>/<name>/) or as stage_<name>.json.
Only the helpers below should read or write the two contract files, so the format has one home.
"""

import json
import os
from collections import Counter, defaultdict, namedtuple
from pathlib import Path

VERSION = 1
META_FILE = "meta.json"
TRACKS_FILE = "tracks.jsonl"

Obj = namedtuple("Obj", "tid cls conf box")      # box = (x1, y1, x2, y2) floats, full-resolution display pixels


def write_meta(cache_dir, meta):
    """Write meta.json. Atomic (temp file + rename) so a reader never sees a half-written file."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_dir / (META_FILE + ".tmp")
    tmp.write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(tmp, cache_dir / META_FILE)


def load_meta(cache_dir):
    return json.loads((Path(cache_dir) / META_FILE).read_text())


class TrackWriter:
    """Appends one line per processed frame to tracks.jsonl (a re-run overwrites the old file).
    Flushed every 50 frames, so a crashed run still leaves a readable prefix."""

    def __init__(self, cache_dir):
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.path = cache_dir / TRACKS_FILE
        self._fh = open(self.path, "w")
        self._n = 0

    def write(self, f, t, objs):
        """objs: iterable of Obj (or (tid, cls, conf, (x1, y1, x2, y2)) tuples)."""
        rows = [[int(o[0]), str(o[1]), round(float(o[2]), 3)] + [round(float(v), 1) for v in o[3]] for o in objs]
        self._fh.write(json.dumps({"f": int(f), "t": round(float(t), 4), "objs": rows}, separators=(",", ":")) + "\n")
        self._n += 1
        if self._n % 50 == 0:
            self._fh.flush()

    def close(self):
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def iter_frames(cache_dir):
    """Yield (f, t, [Obj, ...]) for every processed frame, in order. One line at a time: a 20-minute cache does
    not have to fit in memory. A truncated last line (the run died mid-write) ends the iteration quietly."""
    with open(Path(cache_dir) / TRACKS_FILE) as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if fh.read().strip():
                    raise ValueError(f"{TRACKS_FILE} line {n} is corrupt")
                return
            yield row["f"], row["t"], [Obj(o[0], o[1], o[2], tuple(o[3:7])) for o in row["objs"]]


def tracks_by_id(cache_dir):
    """{tid: [(f, t, Obj), ...]} with each track's samples in frame order."""
    tracks = defaultdict(list)
    for f, t, objs in iter_frames(cache_dir):
        for o in objs:
            tracks[o.tid].append((f, t, o))
    return dict(tracks)


def track_class(samples):
    """Majority class of one track: the class seen on most frames; a tie goes to the class with the higher summed
    confidence, then to the alphabetically first. `samples` is a tracks_by_id() value (or a plain list of Obj).
    A track's class flickers between look-alike classes (Car/MPV, Rickshaw/Easybike); the majority is the stable label."""
    votes, weight = Counter(), Counter()
    for s in samples:
        o = s if isinstance(s, Obj) else s[2]
        votes[o.cls] += 1
        weight[o.cls] += o.conf
    if not votes:
        return None
    return min(votes, key=lambda c: (-votes[c], -weight[c], c))
