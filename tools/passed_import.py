#!/usr/bin/env python3
"""Passed vehicles from the processed videos: the corridor build and the field-test runs (docs/VEHICLES.md).

Run on the laptop, where the results are:

    .venv/bin/python tools/passed_import.py build --dry-run       # what it found, nothing written
    .venv/bin/python tools/passed_import.py build                 # -> data/import/passed_bundle.json.gz
    .venv/bin/python tools/passed_import.py load --dry-run        # what loading it into data/ would change
    .venv/bin/python tools/passed_import.py load                  # into this laptop's dashboard (data/surveillance.db)
    .venv/bin/python tools/passed_import.py status                # what is loaded
    .venv/bin/python tools/passed_import.py clear --dry-run       # remove imported rows (all, or --dataset ID)

`load` is idempotent: the same bundle twice changes nothing; a newer bundle replaces its datasets' rows.

To the website: the bundle is one file (rows plus small plate pictures; the vehicle photos of the corridor are already
on the server with the 3D data). Either sign in as an administrator, open Passed vehicles, press "Import" and choose the
file; or copy it to <server data folder>/import/passed_bundle.json.gz, where the server loads it at its next start
(deploy/README.md). Plates are personal data: the bundle stays on the laptop and the server, nowhere else.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from surveillance import passed_import as PI  # noqa: E402

DEFAULT_BUNDLE = f"data/{PI.PENDING_DIR}/{PI.BUNDLE_NAME}"


def _path(p):
    p = Path(p).expanduser()
    return p if p.is_absolute() else ROOT / p


def cmd_build(a):
    places = json.loads(_path(a.places).read_text()) if a.places else None
    bundle = PI.build(_path(a.corridor_view), _path(a.corridor_results), _path(a.fieldtest), places=places,
                      sources=[s.strip() for s in a.sources.split(",") if s.strip()])
    rows = sum(len(d["rows"]) for d in bundle["datasets"])
    pics = sum(len(v) for v in bundle["images"].values())
    size = sum(len(b) for v in bundle["images"].values() for b in v.values()) * 3 // 4
    print(f"{len(bundle['datasets'])} datasets, {rows} rows, {pics} plate pictures (~{size / 1e6:.1f} MB)")
    if a.dry_run:
        print("dry run: nothing written")
        return
    out = PI.write(bundle, _path(a.out))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


def _store(data):
    from surveillance.store import Store
    return Store(_path(data) / "surveillance.db")


def cmd_load(a):
    raw = _path(a.bundle).read_bytes()
    store = _store(a.data)
    out = PI.load(store, _path(a.data), PI.read(raw), sha256=PI.sha256_of(raw), who="tools/passed_import.py",
                  dry_run=a.dry_run)
    for d in out["datasets"]:
        print(f"{d['id']:40} {d['rows']:6} rows: +{d['inserted']} ~{d['updated']} -{d['deleted']} ={d['unchanged']}")
    print(f"pictures: {out['pictures_written']} to write, {out['pictures_removed']} to remove"
          + (" (dry run: nothing changed)" if a.dry_run else ""))
    if not a.dry_run:
        n = sum(d["inserted"] + d["updated"] + d["deleted"] for d in out["datasets"])
        store.audit(None, "passed.import", "passed_vehicles", "", f"{_path(a.bundle).name}: {n} rows changed "
                    "(tools/passed_import.py)")


def cmd_clear(a):
    out = PI.clear(_store(a.data), _path(a.data), dataset=a.dataset, dry_run=a.dry_run)
    print(f"{out['rows']} imported rows in {', '.join(out['datasets']) or 'no dataset'}"
          + (" would be removed (dry run)" if a.dry_run else " removed"))


def cmd_status(a):
    rows = PI.imports(_store(a.data))
    for r in rows:
        print(f"{r['dataset']:40} {r['rows']:6} rows, bundle {r['bundle_sha256'][:12]} made {r['bundle_made_at']}")
    if not rows:
        print("nothing imported")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="result folders -> bundle file")
    b.add_argument("--corridor-view", default="dataset11december/corridor/view")
    b.add_argument("--corridor-results", default="dataset11december/corridor/results")
    b.add_argument("--fieldtest", default="Dataset02/results", help="field-test result folders")
    b.add_argument("--sources", default=",".join(PI.SOURCES), help="comma list of corridor, fieldtest")
    b.add_argument("--places", help="JSON {recording stem: place name} to name the footbridges")
    b.add_argument("--out", default=DEFAULT_BUNDLE)
    b.add_argument("--dry-run", action="store_true")
    b.set_defaults(fn=cmd_build)
    ld = sub.add_parser("load", help="bundle -> a data folder's database")
    ld.add_argument("--bundle", default=DEFAULT_BUNDLE)
    ld.add_argument("--data", default="data", help="the data folder (its surveillance.db and passed/)")
    ld.add_argument("--dry-run", action="store_true")
    ld.set_defaults(fn=cmd_load)
    c = sub.add_parser("clear", help="remove imported rows")
    c.add_argument("--data", default="data")
    c.add_argument("--dataset", help="only this dataset (see status)")
    c.add_argument("--dry-run", action="store_true")
    c.set_defaults(fn=cmd_clear)
    s = sub.add_parser("status", help="what is imported")
    s.add_argument("--data", default="data")
    s.set_defaults(fn=cmd_status)
    a = p.parse_args(argv)
    try:
        a.fn(a)
    except PI.BundleError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
