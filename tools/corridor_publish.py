#!/usr/bin/env python3
"""Publish the corridor 3D page's data to the bucket. Run ON THE LAPTOP after `tools/corridor.py build`:

    .venv/bin/python tools/corridor_publish.py                       # dataset11december/corridor/view -> corridor/view/
    .venv/bin/python tools/corridor_publish.py --dry-run             # only say what would be sent

The server pulls it into its data folder (tools/objstore_sync.py corridor-pull, run by the dhaka-traffic-corridor
timer and by deploy/push.sh), where surveillance/api_corridor.py serves it to signed-in staff.

Credentials: a private KEY=VALUE file with S3_ENDPOINT, S3_REGION, S3_BUCKET, S3_ACCESS_KEY_ID and
S3_SECRET_ACCESS_KEY (default ~/.oci/trafficbd-s3.env, written when the bucket's key was made). Nothing is printed
from it. Left out, as deploy/push_corridor.sh does: the by-eye check page, the accuracy files and links.json; and
the thumbnails no vehicle in vehicles.json uses.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from surveillance import objstore  # noqa: E402

EXCLUDE = ("check.html", "accuracy_*.json", "links.json")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--view", default="dataset11december/corridor/view")
    p.add_argument("--env-file", default="~/.oci/trafficbd-s3.env")
    p.add_argument("--prefix", default="corridor/view/")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    view = Path(a.view)
    if not (view / "scene.json").is_file() or not (view / "vehicles.json").is_file():
        sys.exit(f"{view} has no scene.json / vehicles.json: run tools/corridor.py build first")
    env_file = Path(a.env_file).expanduser()
    env = dict(os.environ)
    if env_file.is_file():
        if env_file.stat().st_mode & 0o077:
            print(f"warning: {env_file} is readable by other users; chmod 600 it", file=sys.stderr)
        env.update(objstore.load_env_file(env_file))
    try:
        s3, bucket = objstore.client(env)
    except objstore.ConfigError as e:
        sys.exit(f"{e} (looked in {env_file} and the environment)")
    # thumbnails: only those the page shows (vehicles.json); the build keeps one pair per track for the local
    # check page, about five times as many, and every object costs a request on the free tier
    import json
    used = {p for v in json.loads((view / "vehicles.json").read_text())["vehicles"] for p in (v.get("thumbs") or {}).values()}
    skip = lambda rel: rel.startswith("thumbs/") and rel not in used   # noqa: E731
    objstore.publish(s3, bucket, view, a.prefix, exclude=EXCLUDE, dry_run=a.dry_run, skip=skip)
    if not a.dry_run:
        print("on the server it arrives within 6 hours, or at once with:  sudo systemctl start dhaka-traffic-corridor")


if __name__ == "__main__":
    main()
