#!/usr/bin/env python3
"""Object storage jobs ON THE SERVER (systemd runs them with /etc/dhaka-traffic.env; see deploy/setup.sh):

    objstore_sync.py check            can the server reach the bucket? (prints OK or the error, never a key)
    objstore_sync.py backup           data folder -> backup/data/   (dhaka-traffic-backup.timer, hourly)
    objstore_sync.py corridor-pull    corridor/view/ -> <data>/corridor/view/   (dhaka-traffic-corridor.timer, 6-hourly)
    objstore_sync.py restore-data     backup/data/ -> data folder, for a rebuilt server (keeps files already there)
    objstore_sync.py db-snapshot      the database -> db/surveillance.db.gz   (dhaka-traffic-dbcopy.timer, every 15 min)
    objstore_sync.py db-restore       db/surveillance.db.gz -> the database, only when there is none (before start)

To run one by hand:  sudo systemctl start dhaka-traffic-backup   (the settings file is root-only).
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from surveillance import objstore  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("job", choices=["check", "backup", "corridor-pull", "restore-data", "db-snapshot", "db-restore"])
    p.add_argument("--data", default=os.environ.get("TRAFFIC_DATA_DIR") or str(Path.home() / "dhaka-traffic-data"))
    p.add_argument("--max-file-mb", type=int, default=int(os.environ.get("BACKUP_MAX_FILE_MB") or 300))
    a = p.parse_args(argv)
    try:
        s3, bucket = objstore.client()
    except objstore.ConfigError as e:
        print(f"{e}: add the S3_* settings to /etc/dhaka-traffic.env", file=sys.stderr)
        return 3
    if a.job == "check":
        s3.head_bucket(Bucket=bucket)
        print(f"OK: bucket {bucket} reachable")
    elif a.job == "backup":
        objstore.backup(s3, bucket, a.data, max_bytes=a.max_file_mb << 20)
    elif a.job == "restore-data":
        objstore.restore_backup(s3, bucket, a.data)
    elif a.job == "db-snapshot":
        objstore.snapshot_db(s3, bucket, Path(a.data) / "surveillance.db")
    elif a.job == "db-restore":
        objstore.restore_db(s3, bucket, Path(a.data) / "surveillance.db")
    else:
        objstore.pull(s3, bucket, "corridor/view/", Path(a.data) / "corridor" / "view")
    return 0


if __name__ == "__main__":
    sys.exit(main())
