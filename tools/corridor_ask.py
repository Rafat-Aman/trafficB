#!/usr/bin/env python3
"""The Ask page's corridor mode from the command line (docs/QUERY.md, "Corridor mode").

    # on the laptop, after tools/corridor.py build: facts, pictures every 5 s, the bus-stand check
    .venv/bin/python tools/corridor_ask.py index

    # on the server (where the Qwen key is): describe every vehicle once from its pictures (resumable)
    .venv/bin/python tools/corridor_ask.py describe --data ~/dhaka-traffic-data

    # ask a question the way the page does (prints the answer as JSON)
    .venv/bin/python tools/corridor_ask.py ask "how many buses passed Kuril between 12:30 and 12:40?"
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def cmd_index(a):
    from surveillance.corridor import ask_facts
    t0 = time.time()
    ask_facts.build(a.view, a.results, a.dataset, a.calib, frames=not a.no_frames, busstop_check=not a.no_busstop,
                    every=a.every)
    print(f"done in {time.time() - t0:.0f} s")


def cmd_describe(a):
    from surveillance import corridor_ask as CA
    view, extra = CA.dirs(a.data)
    res = CA.describe_all(view, extra, limit=a.limit, batch=a.batch, workers=a.workers, redo=a.redo)
    print(json.dumps(res, indent=1))


def cmd_ask(a):
    from surveillance import corridor_ask as CA
    view, extra = CA.dirs(a.data) if a.data else (Path(a.view), Path(a.view).parent / "ask")
    c = CA.load(view, extra)
    r = CA.answer(c, a.question, use_qwen=not a.no_qwen)
    print(json.dumps(r, indent=1, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = "dataset11december"
    i = sub.add_parser("index", help="facts, pictures and the bus-stand check into <view>/ask/ (laptop)")
    i.add_argument("--view", default=f"{d}/corridor/view")
    i.add_argument("--results", default=f"{d}/corridor/results")
    i.add_argument("--dataset", default=d, help="the folder with time_matched/ (shared clock)")
    i.add_argument("--calib", default="surveillance/corridor/sites/airport_rd_20261211_calib.json")
    i.add_argument("--every", type=float, default=5.0, help="seconds between the stored pictures")
    i.add_argument("--no-frames", action="store_true", help="keep the pictures already made")
    i.add_argument("--no-busstop", action="store_true")
    i.set_defaults(fn=cmd_index)
    s = sub.add_parser("describe", help="Qwen describes every vehicle once (server; needs DASHSCOPE_API_KEY, QWEN_BASE_URL)")
    s.add_argument("--data", required=True, help="the site's data folder (corridor/view inside it)")
    s.add_argument("--limit", type=int, default=0, help="stop after this many vehicles (0 = all)")
    s.add_argument("--batch", type=int, default=6, help="vehicles per Qwen call")
    s.add_argument("--workers", type=int, default=3)
    s.add_argument("--redo", action="store_true", help="describe again even vehicles that have a description")
    s.set_defaults(fn=cmd_describe)
    q = sub.add_parser("ask", help="answer one question as the page does")
    q.add_argument("question")
    q.add_argument("--data", default="", help="the site's data folder (server)")
    q.add_argument("--view", default=f"{d}/corridor/view", help="the view folder (laptop)")
    q.add_argument("--no-qwen", action="store_true", help="rules only, no Qwen call")
    q.set_defaults(fn=cmd_ask)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
