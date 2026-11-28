#!/usr/bin/env python3
"""Field-test harness CLI: decode the 8K footage once, detect + track once, then run the plug-in stages on the cache.

    ./.venv/bin/python tools/field_test.py harvest --video V --out DIR [--imgsz N] [--step K] [--start F] [--stop F]
                                           [--tracker botsort|bytetrack] [--no-reid] [--device D] [--model PT]
                                           [--only-consumers plates,background,indicators|none]
    ./.venv/bin/python tools/field_test.py stage NAME --out DIR [--opt key=value ...]
    ./.venv/bin/python tools/field_test.py all --video V --out DIR [harvest options] [--opt key=value ...]
    ./.venv/bin/python tools/field_test.py replay --out DIR [--only-consumers a,b] [--start F] [--stop F] [--video V]
                                           # re-run the consumers on an existing cache: no detector, ids unchanged
    ./.venv/bin/python tools/field_test.py check --out DIR          # numbers + DIR/check.jpg for a finished cache

Stages run in this order: background, roadmarks, roadrules, plates, indicators, rules, render, report; a stage whose
module does not exist yet is skipped. --opt values reach the stage as strings. Cache format: surveillance/fieldtest/cache.py.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from surveillance.fieldtest import check as check_mod  # noqa: E402
from surveillance.fieldtest import resources  # noqa: E402
from surveillance.fieldtest import harvest as harvest_mod  # noqa: E402
from surveillance.fieldtest import stages  # noqa: E402


def parse_opts(pairs):
    opts = {}
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit(f"--opt expects key=value, got {p!r}")
        k, v = p.split("=", 1)
        opts[k.strip()] = v
    return opts


def parse_only(value):
    """--only-consumers: None (not given) = every consumer that exists, "none" = no consumer (tracks only), else a list."""
    if value is None:
        return None
    if value.strip().lower() == "none":
        return []
    return [s.strip() for s in value.split(",") if s.strip()]


def add_harvest_args(p):
    p.add_argument("--video", required=True)
    p.add_argument("--out", required=True, help="cache directory")
    p.add_argument("--model", default="bd_vehicles_best.pt")
    p.add_argument("--imgsz", type=int, default=960, help="detector input size: the frame is shrunk to this long side")
    p.add_argument("--step", type=int, default=1, help="process every K-th frame")
    p.add_argument("--start", type=int, default=0, help="first frame (file frame number)")
    p.add_argument("--stop", type=int, default=None, help="stop before this frame (exclusive)")
    p.add_argument("--tracker", default="botsort", choices=["botsort", "bytetrack"])
    p.add_argument("--no-reid", action="store_true", help="BoT-SORT without appearance features")
    p.add_argument("--device", default=None, help='"0" for the first GPU, "cpu"; default: GPU if there is one')
    p.add_argument("--only-consumers", default=None, help="comma list of consumer modules to load (default: all that exist); 'none' = tracks only, no consumer")


def run_harvest(a):
    consumers = harvest_mod.discover_consumers(only=parse_only(a.only_consumers))
    return harvest_mod.harvest(a.video, a.out, model=a.model, imgsz=a.imgsz, tracker=a.tracker, reid=not a.no_reid,
                               step=a.step, start=a.start, stop=a.stop, device=a.device, consumers=consumers)


def main(argv=None):
    resources.set_thread_env()      # before anything imports torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_harvest_args(sub.add_parser("harvest", help="decode + detect + track, write the cache"))
    sp = sub.add_parser("stage", help="run one post stage on an existing cache")
    sp.add_argument("name", choices=stages.STAGES)
    sp.add_argument("--out", required=True)
    sp.add_argument("--opt", action="append", metavar="key=value")
    sa = sub.add_parser("all", help="harvest, then every stage")
    add_harvest_args(sa)
    sa.add_argument("--opt", action="append", metavar="key=value")
    sr = sub.add_parser("replay", help="re-run the consumers on an existing cache (no detection, same track ids)")
    sr.add_argument("--out", required=True, help="cache directory")
    sr.add_argument("--only-consumers", default=None, help="comma list of consumer modules to load")
    sr.add_argument("--start", type=int, default=None)
    sr.add_argument("--stop", type=int, default=None, help="exclusive")
    sr.add_argument("--video", default=None, help="the video, if it is no longer where meta.json says")
    sc = sub.add_parser("check", help="sanity numbers and an overlay picture for a cache")
    sc.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "harvest":
        run_harvest(a)
    elif a.cmd == "stage":
        stages.run_stage(a.name, a.out, parse_opts(a.opt))
    elif a.cmd == "all":
        opts = parse_opts(a.opt)
        run_harvest(a)
        results = stages.run_all(a.out, opts)
        failed = [n for n, r in results.items() if isinstance(r, dict) and "error" in r]
        if failed:
            print(f"stages failed: {', '.join(failed)}", file=sys.stderr)
            return 1
    elif a.cmd == "replay":
        harvest_mod.replay(a.out, only=parse_only(a.only_consumers), start=a.start, stop=a.stop, video=a.video)
    elif a.cmd == "check":
        check_mod.check(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
