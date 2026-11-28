"""Offline field-test harness: decode 8K phone footage once, detect + track vehicles once, and let plug-ins reuse both.

    video.py    VideoReader: frames in DISPLAY orientation, decoded in a background thread
    cache.py    the track-cache format every plug-in reads (meta.json + tracks.jsonl)  <- THE CONTRACT
    harvest.py  one decode pass: detect + track, write the cache, hand each full-resolution frame to the consumers;
                replay() re-runs the consumers on an existing cache (no detector, same track ids)
    stages.py   post stages (modules exposing run(cache_dir, opts)) in a fixed order
    check.py    sanity numbers and an overlay picture for a finished cache

Run it with tools/field_test.py (harvest | replay | stage | all | check).
"""
