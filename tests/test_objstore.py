"""Object storage mirrors (surveillance/objstore.py) against an in-memory fake of the S3 API; no network.

Run: .venv/bin/python -m unittest tests.test_objstore -v
"""
import hashlib
import io
import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from surveillance import objstore

ROOT = Path(__file__).resolve().parents[1]


class Missing(Exception):
    response = {"Error": {"Code": "NoSuchKey"}, "ResponseMetadata": {"HTTPStatusCode": 404}}


class FakeS3:
    """The calls objstore makes, kept in a dict; counts requests like the free tier does."""

    def __init__(self):
        self.objects, self.requests = {}, 0

    def put_object(self, Bucket, Key, Body, ContentType=None, Metadata=None):
        self.requests += 1
        data = Body if isinstance(Body, bytes) else Body.read()
        self.objects[(Bucket, Key)] = {"data": data, "type": ContentType, "meta": Metadata or {}}

    def get_object(self, Bucket, Key):
        self.requests += 1
        if (Bucket, Key) not in self.objects:
            raise Missing()
        o = self.objects[(Bucket, Key)]
        return {"Body": io.BytesIO(o["data"]), "Metadata": dict(o["meta"])}

    def delete_object(self, Bucket, Key):
        self.requests += 1
        self.objects.pop((Bucket, Key), None)

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
        self.requests += 1
        keys = sorted(k for b, k in self.objects if b == Bucket and k.startswith(Prefix))
        start = int(ContinuationToken or 0)
        page = keys[start:start + 2]                 # tiny pages, to exercise continuation
        out = {"Contents": [{"Key": k, "Size": len(self.objects[(Bucket, k)]["data"]),
                             "ETag": '"%s"' % hashlib.md5(self.objects[(Bucket, k)]["data"]).hexdigest()} for k in page],
               "IsTruncated": start + 2 < len(keys)}
        if out["IsTruncated"]:
            out["NextContinuationToken"] = str(start + 2)
        return out

    def keys(self, prefix=""):
        return sorted(k for _, k in self.objects if k.startswith(prefix))


def write(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


quiet = lambda *a: None


class Settings(unittest.TestCase):
    def test_missing_settings_are_named_without_values(self):
        with self.assertRaises(objstore.ConfigError) as cm:
            objstore.settings({"S3_BUCKET": "b", "S3_SECRET_ACCESS_KEY": "very-secret"})
        msg = str(cm.exception)
        self.assertIn("S3_ENDPOINT", msg)
        self.assertNotIn("very-secret", msg)
        with self.assertRaises(objstore.ConfigError):
            objstore.settings({k: "x" for k in objstore.ENV_NAMES})                # http, not https

    def test_client_turns_off_default_checksums_and_uses_path_style(self):
        env = {"S3_ENDPOINT": "https://ns.compat.objectstorage.ap-singapore-2.oraclecloud.com",
               "S3_REGION": "ap-singapore-2", "S3_BUCKET": "trafficbd-data",
               "S3_ACCESS_KEY_ID": "AKID", "S3_SECRET_ACCESS_KEY": "SECRET"}
        s3, bucket = objstore.client(env)
        self.assertEqual(bucket, "trafficbd-data")
        cfg = s3.meta.config
        self.assertEqual(cfg.s3["addressing_style"], "path")
        self.assertEqual(cfg.request_checksum_calculation, "when_required")
        self.assertEqual(cfg.response_checksum_validation, "when_required")

    def test_env_file(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "s3.env"
            f.write_text("# comment\nexport S3_BUCKET='trafficbd-data'\nS3_REGION=ap-singapore-2\n\nNOEQUALS\n")
            self.assertEqual(objstore.load_env_file(f), {"S3_BUCKET": "trafficbd-data", "S3_REGION": "ap-singapore-2"})

    def test_unsafe_keys_are_refused(self):
        for bad in ("../x", "/etc/passwd", "a/../../b", ".hidden", "a\\b", "", "a/./b"):
            with self.assertRaises(ValueError, msg=bad):
                objstore.safe_rel(bad)
        self.assertEqual(objstore.safe_rel("video/a.mp4"), "video/a.mp4")


class PublishAndPull(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.view, self.server = self.d / "view", self.d / "server" / "corridor" / "view"
        write(self.view / "scene.json", b'{"a":1}')
        write(self.view / "vehicles.json", b'{"v":[]}')
        write(self.view / "video" / "cam.mp4", b"\x00" * 1000)
        write(self.view / "ground" / "cam.webp", b"RIFF....WEBP")
        write(self.view / "check.html", b"<html>team only</html>")
        write(self.view / "accuracy_plates.json", b"{}")
        write(self.view / "links.json", b"[]")
        self.s3 = FakeS3()

    def tearDown(self):
        self.tmp.cleanup()

    def publish(self, **kw):
        return objstore.publish(self.s3, "b", self.view, "corridor/view/",
                                exclude=("check.html", "accuracy_*.json", "links.json"), log=quiet, **kw)

    def test_publish_sends_only_page_files_with_types_and_a_manifest(self):
        st = self.publish()
        self.assertEqual(st["sent"], 4)
        self.assertEqual(self.s3.keys(), ["corridor/view/ground/cam.webp", "corridor/view/manifest.json",
                                          "corridor/view/scene.json", "corridor/view/vehicles.json",
                                          "corridor/view/video/cam.mp4"])
        self.assertEqual(self.s3.objects[("b", "corridor/view/video/cam.mp4")]["type"], "video/mp4")
        self.assertEqual(self.s3.objects[("b", "corridor/view/ground/cam.webp")]["type"], "image/webp")
        man = json.loads(self.s3.objects[("b", "corridor/view/manifest.json")]["data"])
        self.assertEqual(set(man["files"]), {"scene.json", "vehicles.json", "video/cam.mp4", "ground/cam.webp"})

    def test_publish_again_sends_only_changes_and_deletes_removed_files(self):
        self.publish()
        before = self.s3.requests
        self.assertEqual(self.publish()["sent"], 0)
        self.assertEqual(self.s3.requests - before, 2)        # read the manifest, write it again
        write(self.view / "scene.json", b'{"a":2}')
        (self.view / "ground" / "cam.webp").unlink()
        st = self.publish()
        self.assertEqual((st["sent"], st["deleted"]), (1, 1))
        self.assertNotIn("corridor/view/ground/cam.webp", self.s3.keys())

    def test_dry_run_changes_nothing(self):
        st = self.publish(dry_run=True)
        self.assertEqual(st["sent"], 4)
        self.assertEqual(self.s3.keys(), [])

    def test_pull_mirrors_and_costs_one_request_when_nothing_changed(self):
        self.assertEqual(objstore.pull(self.s3, "b", "corridor/view/", self.server, log=quiet)["fetched"], 0)  # empty
        self.publish()
        st = objstore.pull(self.s3, "b", "corridor/view/", self.server, log=quiet)
        self.assertEqual(st["fetched"], 4)
        self.assertEqual((self.server / "video" / "cam.mp4").read_bytes(), b"\x00" * 1000)
        self.assertFalse((self.server / "check.html").exists())
        before = self.s3.requests
        self.assertEqual(objstore.pull(self.s3, "b", "corridor/view/", self.server, log=quiet)["fetched"], 0)
        self.assertEqual(self.s3.requests - before, 1)
        write(self.view / "vehicles.json", b'{"v":[1]}')
        (self.view / "ground" / "cam.webp").unlink()
        self.publish()
        write(self.server / "local_only.txt", b"keep me")       # not from the bucket: left alone
        st = objstore.pull(self.s3, "b", "corridor/view/", self.server, log=quiet)
        self.assertEqual((st["fetched"], st["removed"]), (1, 1))
        self.assertEqual((self.server / "vehicles.json").read_bytes(), b'{"v":[1]}')
        self.assertFalse((self.server / "ground" / "cam.webp").exists())
        self.assertTrue((self.server / "local_only.txt").exists())
        self.assertFalse(any(p.name.startswith(".dl-") for p in self.server.rglob("*")))

    def test_a_manifest_naming_paths_outside_the_folder_is_refused(self):
        self.s3.put_object(Bucket="b", Key="corridor/view/manifest.json",
                           Body=json.dumps({"files": {"../../.bashrc": {"size": 1, "md5": "x"}}}).encode())
        with self.assertRaises(ValueError):
            objstore.pull(self.s3, "b", "corridor/view/", self.server, log=quiet)
        self.assertFalse((self.d / "server" / ".bashrc").exists())


class Backup(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name) / "data"
        for rel, b in {"evidence/cam1/a.jpg": b"A" * 10, "uploads/job1/video.mp4": b"V" * 50,
                       "outbox/mail1.eml": b"M", "vlm_settings.json": b"{}", "surveillance.db": b"DB",
                       "surveillance.db-wal": b"W", "surveillance.db-litestream/ltx/0001": b"L",
                       "gpu_bundle/x.tar": b"T", "runs/job1/report.html": b"R", "corridor/view/scene.json": b"{}",
                       "evidence/cam1/b.jpg.part": b"P", "notes.txt": b"N"}.items():
            write(self.data / rel, b)
        self.s3 = FakeS3()

    def tearDown(self):
        self.tmp.cleanup()

    def test_backup_sends_the_irreplaceable_files_only(self):
        st = objstore.backup(self.s3, "b", self.data, log=quiet)
        self.assertEqual(self.s3.keys("backup/data/"), ["backup/data/evidence/cam1/a.jpg", "backup/data/outbox/mail1.eml",
                                                        "backup/data/uploads/job1/video.mp4",
                                                        "backup/data/vlm_settings.json"])
        self.assertEqual(st["sent"], 4)
        self.assertEqual(os.stat(self.data / objstore.BACKUP_STATE).st_mode & 0o777, 0o600)

    def test_second_run_is_free_then_changes_and_deletions_follow(self):
        objstore.backup(self.s3, "b", self.data, log=quiet)
        before = self.s3.requests
        self.assertEqual(objstore.backup(self.s3, "b", self.data, log=quiet)["sent"], 0)
        self.assertEqual(self.s3.requests, before)            # nothing changed: no request at all
        write(self.data / "evidence/cam1/c.jpg", b"C")
        os.utime(self.data / "outbox/mail1.eml", ns=(time.time_ns(), time.time_ns() + 10**9))  # touched, same bytes
        (self.data / "uploads/job1/video.mp4").unlink()
        st = objstore.backup(self.s3, "b", self.data, log=quiet)
        self.assertEqual((st["sent"], st["deleted"]), (1, 1))
        self.assertIn("backup/data/evidence/cam1/c.jpg", self.s3.keys())
        self.assertNotIn("backup/data/uploads/job1/video.mp4", self.s3.keys())

    def test_new_server_learns_the_bucket_instead_of_sending_everything_again(self):
        objstore.backup(self.s3, "b", self.data, log=quiet)
        (self.data / objstore.BACKUP_STATE).unlink()
        st = objstore.backup(self.s3, "b", self.data, log=quiet)
        self.assertEqual(st["sent"], 0)

    def test_a_rebuilt_server_gets_its_files_back(self):
        objstore.backup(self.s3, "b", self.data, log=quiet)
        fresh = Path(self.tmp.name) / "fresh"
        write(fresh / "outbox/mail1.eml", b"M")                         # already there: kept
        st = objstore.restore_backup(self.s3, "b", fresh, log=quiet)
        self.assertEqual((st["fetched"], st["kept"]), (3, 1))
        self.assertEqual((fresh / "evidence/cam1/a.jpg").read_bytes(), b"A" * 10)
        self.s3.put_object(Bucket="b", Key="backup/data/../escape", Body=b"x")
        with self.assertRaises(ValueError):
            objstore.restore_backup(self.s3, "b", fresh, log=quiet)

    def test_big_files_are_left_out(self):
        st = objstore.backup(self.s3, "b", self.data, max_bytes=20, log=quiet)
        self.assertEqual(st["too_big"], 1)
        self.assertNotIn("backup/data/uploads/job1/video.mp4", self.s3.keys())


class PublishRecovery(unittest.TestCase):
    def test_skip_and_recovery_after_an_interrupted_upload(self):
        d = Path(tempfile.mkdtemp())
        for rel, body in (("scene.json", b"{}"), ("thumbs/a.jpg", b"aa"), ("thumbs/b.jpg", b"bbb"), ("thumbs/c.jpg", b"c")):
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            (d / rel).write_bytes(body)
        s3 = FakeS3()
        # an earlier upload got as far as these two objects and never wrote its manifest
        s3.put_object(Bucket="b", Key="corridor/view/thumbs/a.jpg", Body=b"aa")
        s3.put_object(Bucket="b", Key="corridor/view/thumbs/c.jpg", Body=b"c")     # not wanted any more
        n = s3.requests
        # the skip test looks like corridor_publish's (everything under thumbs/ but a.jpg and b.jpg): folders survive it
        skip = lambda rel: rel.startswith("thumbs/") and rel not in ("thumbs/a.jpg", "thumbs/b.jpg")   # noqa: E731
        st = objstore.publish(s3, "b", d, "corridor/view/", skip=skip, log=lambda *a: None)
        self.assertEqual((st["files"], st["sent"], st["deleted"]), (3, 2, 1))     # a.jpg kept, c.jpg removed
        self.assertEqual(s3.keys("corridor/view/"), sorted(["corridor/view/" + objstore.MANIFEST, "corridor/view/scene.json",
                                                            "corridor/view/thumbs/a.jpg", "corridor/view/thumbs/b.jpg"]))
        self.assertNotIn("corridor/view/thumbs/c.jpg", s3.keys())
        again = objstore.publish(s3, "b", d, "corridor/view/", skip=skip, log=lambda *a: None)
        self.assertEqual((again["sent"], again["deleted"]), (0, 0))


class DatabaseCopy(unittest.TestCase):
    """snapshot_db / restore_db: a consistent copy of the SQLite database in the bucket, and its way back."""

    def setUp(self):
        import sqlite3
        self.dir = Path(tempfile.mkdtemp())
        self.db = self.dir / "surveillance.db"
        con = sqlite3.connect(self.db)
        con.execute("PRAGMA journal_mode=WAL")                     # as the dashboard runs it
        con.execute("CREATE TABLE cases (id INTEGER PRIMARY KEY, plate TEXT)")
        con.executemany("INSERT INTO cases (plate) VALUES (?)", [("x%d" % i,) for i in range(50)])
        con.commit()
        self.con = con                                              # kept open: the copy is taken while it is
        self.s3 = FakeS3()

    def tearDown(self):
        self.con.close()

    def rows(self, path):
        import sqlite3
        c = sqlite3.connect(path)
        try:
            return c.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
        finally:
            c.close()

    def test_copy_uploads_once_per_change(self):
        first = objstore.snapshot_db(self.s3, "b", self.db, log=lambda *a: None)
        self.assertTrue(first)
        self.assertEqual(self.s3.keys("db/"), [objstore.DB_KEY])
        meta = self.s3.objects[("b", objstore.DB_KEY)]
        self.assertEqual(meta["type"], "application/gzip")
        self.assertEqual(meta["meta"]["sha256"], first)
        n = self.s3.requests
        self.assertIsNone(objstore.snapshot_db(self.s3, "b", self.db, log=lambda *a: None))   # unchanged: no upload
        self.assertEqual(self.s3.requests, n)
        self.con.execute("INSERT INTO cases (plate) VALUES ('new')")
        self.con.commit()
        self.assertNotEqual(objstore.snapshot_db(self.s3, "b", self.db, log=lambda *a: None), first)
        self.assertEqual(self.s3.requests, n + 1)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir() if p.name.startswith(".dbcopy")), [])   # no leftovers

    def test_restore_brings_the_copy_back_only_where_there_is_no_database(self):
        objstore.snapshot_db(self.s3, "b", self.db, log=lambda *a: None)
        target = self.dir / "rebuilt" / "surveillance.db"
        self.assertTrue(objstore.restore_db(self.s3, "b", target, log=lambda *a: None))
        self.assertEqual(self.rows(target), 50)
        self.assertEqual(oct(target.stat().st_mode & 0o777), oct(0o600))
        self.assertFalse(objstore.restore_db(self.s3, "b", target, log=lambda *a: None))     # present: untouched
        self.assertFalse(objstore.restore_db(FakeS3(), "b", self.dir / "fresh" / "surveillance.db", log=lambda *a: None))

    def test_a_damaged_copy_is_refused_and_nothing_is_written(self):
        objstore.snapshot_db(self.s3, "b", self.db, log=lambda *a: None)
        import gzip
        o = self.s3.objects[("b", objstore.DB_KEY)]
        o["data"] = gzip.compress(gzip.decompress(o["data"])[:-4096] + b"\0" * 4096)     # same size, other content
        target = self.dir / "rebuilt" / "surveillance.db"
        with self.assertRaises(RuntimeError):
            objstore.restore_db(self.s3, "b", target, log=lambda *a: None)
        self.assertFalse(target.exists())


class Scripts(unittest.TestCase):
    setup = (ROOT / "deploy" / "setup.sh").read_text()

    def heredoc(self, opener):
        lines = self.setup.splitlines()
        start = next(i for i, l in enumerate(lines) if opener in l) + 1
        end = next(i for i in range(start, len(lines)) if lines[i] == "EOF")
        return "\n".join(lines[start:end])

    def test_database_copy_is_a_15_minute_snapshot_timer_not_litestream(self):
        timer = self.heredoc("sudo tee /etc/systemd/system/dhaka-traffic-dbcopy.timer")
        self.assertIn("OnUnitActiveSec=15m", timer)
        self.assertIn("dbcopy)   what=", self.setup)
        self.assertIn("cmd=db-snapshot", self.setup)
        self.assertIn("dhaka-traffic-dbcopy.timer", self.setup.split("enable -q --now", 1)[1].splitlines()[0])
        self.assertNotIn("litestream replicate", self.setup)        # Oracle's S3 API refused Litestream 0.5.20
        self.assertIn("db-restore", (ROOT / "deploy" / "db_restore.sh").read_text())

    def test_services_run_sandboxed_as_the_login_user(self):
        sandbox = self.setup.split('SANDBOX="', 1)[1].split('"', 1)[0]
        for want in ("NoNewPrivileges=yes", "ProtectSystem=strict", "ProtectHome=read-only", "PrivateTmp=yes",
                     "CapabilityBoundingSet=", "UMask=0077"):
            self.assertIn(want, sandbox)
        unit = self.heredoc('sudo tee "$UNIT"')
        self.assertIn("User=$USER", unit)
        self.assertIn("ReadWritePaths=$DATA $APP/models $APP/runs", unit)
        self.assertIn("127.0.0.1 --port 8000", unit)                     # only Caddy faces the network

    def test_deploy_scripts_parse(self):
        for f in ["deploy/setup.sh", "deploy/push.sh", "deploy/push_corridor.sh", "deploy/db_restore.sh",
                  "deploy/oracle/server/migrate_from_azure.sh"]:
            r = subprocess.run(["bash", "-n", str(ROOT / f)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{f}: {r.stderr}")


if __name__ == "__main__":
    unittest.main()
