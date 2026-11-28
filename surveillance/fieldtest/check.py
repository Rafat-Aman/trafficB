"""Sanity numbers and one overlay picture for a finished cache: is the track cache believable before anything is built on it.

    tools/field_test.py check --out <cache>     -> prints the numbers, writes <cache>/check.jpg

The picture is a frame (the one with the most vehicles, away from the clip's edges) shrunk to 1920 px on its long
side with every box, track id and class drawn: boxes on vehicles, in an upright picture, is the whole test.
"""

import json
import statistics
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .cache import iter_frames, load_meta, track_class, tracks_by_id
from .video import VideoReader


def _pct(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(p / 100 * len(values)))] if values else 0


def summarise(cache_dir):
    """Counts that expose a broken cache: tracks, how long they live, classes, box sizes, empty frames."""
    meta = load_meta(cache_dir)
    tracks = tracks_by_id(cache_dir)
    lengths = [len(s) for s in tracks.values()]
    heights = [o.box[3] - o.box[1] for s in tracks.values() for _, _, o in s]
    per_frame = [len(objs) for _, _, objs in iter_frames(cache_dir)]
    return {
        "frames": len(per_frame), "empty_frames": sum(1 for n in per_frame if n == 0),
        "tracks": len(tracks), "tracks_ge_5_frames": sum(1 for n in lengths if n >= 5),
        "track_len_frames": {"min": min(lengths, default=0), "median": statistics.median(lengths) if lengths else 0,
                             "p90": _pct(lengths, 90), "max": max(lengths, default=0)},
        "objs_per_frame": {"mean": round(statistics.mean(per_frame), 2) if per_frame else 0,
                           "max": max(per_frame, default=0)},
        "classes_by_track": dict(Counter(track_class(s) for s in tracks.values()).most_common()),
        "box_height_px": {"p10": round(_pct(heights, 10)), "median": round(_pct(heights, 50)),
                          "p90": round(_pct(heights, 90))},
        "frame_size": [meta["width"], meta["height"]], "step": meta["step"], "det_imgsz": meta["det_imgsz"],
    }


def overlay(cache_dir, out_path=None, long_side=1920):
    """Write the overlay picture; returns its path."""
    cache_dir = Path(cache_dir)
    meta = load_meta(cache_dir)
    rows = [(f, objs) for f, _, objs in iter_frames(cache_dir)]
    if not rows:
        raise ValueError("the cache has no frames")
    lo, hi = len(rows) // 10, len(rows) - len(rows) // 10
    f, objs = max(rows[lo:hi] or rows, key=lambda r: len(r[1]))
    with VideoReader(meta["video"]) as reader:
        img = reader.read_at(f)
    s = long_side / max(img.shape[:2])
    img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    for o in objs:
        colour = tuple(int(c) for c in cv2.cvtColor(
            np.uint8([[[o.tid * 37 % 180, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
        x1, y1, x2, y2 = (round(v * s) for v in o.box)
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
        label = f"{o.tid} {o.cls} {o.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, max(y1 - th - 6, 0)), (x1 + tw + 4, max(y1, th + 6)), colour, -1)
        cv2.putText(img, label, (x1 + 2, max(y1 - 4, th + 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    out_path = Path(out_path or cache_dir / "check.jpg")
    cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out_path


def check(cache_dir, log=print):
    """Print and return the summary, and write check.jpg next to the cache."""
    summary = summarise(cache_dir)
    summary["overlay"] = str(overlay(cache_dir))
    log(json.dumps(summary, indent=2))
    return summary
