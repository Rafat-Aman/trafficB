"""Post stages: what runs on a finished cache, in a fixed order.

A stage is a module surveillance.fieldtest.<name> that exposes

    def run(cache_dir, opts) -> dict      # cache_dir: pathlib.Path, opts: {str: str}, returns a small JSON summary

(the same module may also hold a harvest consumer; plates, background and indicators do). The order is fixed because
later stages read what earlier ones wrote:

    background, roadmarks, roadrules, plates, indicators, helmet, rules, render, report

(roadrules refines the lane permissions that rules reads, so it runs before it; helmet writes helmet/events.json (V6),
which rules merges into rules/events.json, so it runs before rules too.)

A stage whose module does not exist yet is skipped with one log line; a module that exists but breaks is an error
(a stage that raised is recorded in its stage file and, for run_all, the later stages still run on what exists).
Each summary is saved as <cache>/stage_<name>.json. opts values are strings: the stage parses its own.
"""

import importlib
import json
import traceback
from pathlib import Path

from .harvest import module_exists

STAGES = ("background", "roadmarks", "roadrules", "plates", "indicators", "helmet", "rules", "render", "report")
PACKAGE = "surveillance.fieldtest"


def run_stage(name, cache_dir, opts=None, log=print, package=None):
    """Run one stage and save its summary. Returns the summary, or None if the stage module does not exist (or has no
    run()). Exceptions from an existing stage propagate after being saved as {"error", "traceback"}."""
    cache_dir = Path(cache_dir)
    modname = f"{package or PACKAGE}.{name}"
    if not module_exists(modname):
        log(f"stage {name}: {modname} does not exist yet, skipped")
        return None
    mod = importlib.import_module(modname)
    if not callable(getattr(mod, "run", None)):
        log(f"stage {name}: {modname} has no run(cache_dir, opts), skipped")
        return None
    log(f"stage {name}: running")
    try:
        summary = mod.run(cache_dir, dict(opts or {}))
    except Exception as e:
        (cache_dir / f"stage_{name}.json").write_text(json.dumps(
            {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}, indent=2) + "\n")
        raise
    (cache_dir / f"stage_{name}.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    log(f"stage {name}: done")
    return summary


def run_all(cache_dir, opts=None, log=print, names=STAGES, package=None):
    """Every stage in `names`, in order. A stage that raises is logged and recorded, the rest still run (the report
    stage is most useful exactly when something upstream failed). Returns {name: summary | None | {"error": ...}}."""
    results = {}
    for name in names:
        try:
            results[name] = run_stage(name, cache_dir, opts, log, package)
        except Exception as e:
            log(f"stage {name}: FAILED\n{traceback.format_exc()}")
            results[name] = {"error": f"{type(e).__name__}: {e}"}
    return results
