"""The GPU analysis service on the site's side (surveillance/gpu_jobs.py and its routes in server.py).

Runpod is replaced by a fake that records what the site sends and answers from a script; nothing here touches the
network, runs a model or builds the real multi-megabyte code bundle. What is pinned: the signed links (tampering,
expiry), the bundle, safe unpacking of the results archive, one case per event, the job lifecycle (one job at Runpod at
a time, failures, partial results, restarts), the three-day clean-up that keeps evidence, and the routes.
"""

import contextlib
import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import time
import types
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests import test_citation as tc  # noqa: E402
from surveillance import citation as cit  # noqa: E402
from surveillance import gpu_jobs  # noqa: E402

SECRET = "ab" * 32
KEY = "rp-test-key-not-a-real-one"
GPU_ENV = {"GPU_LINK_SECRET": SECRET, "RUNPOD_API_KEY": KEY, "RUNPOD_ENDPOINT_ID": "ep123",
           "PUBLIC_BASE_URL": "https://site.test"}
OWN = ("GPU_LINK_SECRET", "RUNPOD_API_KEY", "RUNPOD_ENDPOINT_ID", "PUBLIC_BASE_URL", "ANALYSIS_BACKEND", "GPU_RULES",
       "UPLOAD_TTL_DAYS", "GPU_JOB_TIMEOUT_MIN")
FAKE_SHA = "cd" * 32


def gpu_env(**extra):
    """The environment with only the GPU settings given here (and the usual ones, unless `extra` overrides)."""
    base = {k: v for k, v in os.environ.items() if k not in OWN}
    return mock.patch.dict(os.environ, {**base, **GPU_ENV, **extra}, clear=True)


class FakeRunpod:
    """Stands in for gpu_jobs._http: records every call, answers /run, /status and /cancel from a script."""

    def __init__(self):
        self.calls, self.status, self.cancelled, self.n, self.raises, self.http_status = [], {}, [], 0, None, 200

    def __call__(self, method, url, payload=None, headers=None, timeout=30):
        self.calls.append({"method": method, "url": url, "payload": payload, "headers": headers or {}})
        if self.raises:
            raise self.raises
        if self.http_status != 200:
            return self.http_status, {}
        if url.endswith("/run"):
            self.n += 1
            self.status.setdefault(f"rp-{self.n}", {"status": "IN_QUEUE"})
            return 200, {"id": f"rp-{self.n}", "status": "IN_QUEUE"}
        rid = url.rsplit("/", 1)[1]
        if "/cancel/" in url:
            self.cancelled.append(rid)
            self.status[rid] = {"status": "CANCELLED"}
            return 200, {"status": "CANCELLED"}
        if rid not in self.status:
            return 404, {}
        return 200, self.status[rid]

    def runs(self):
        return [c for c in self.calls if c["url"].endswith("/run")]


def tar_bytes(members):
    """A tar made of (name, kind, data) members: kind 'file', 'dir', 'sym', 'hard' or 'dev'."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, kind, data in members:
            info = tarfile.TarInfo(name)
            if kind == "dir":
                info.type = tarfile.DIRTYPE
                tf.addfile(info)
            elif kind in ("sym", "hard"):
                info.type, info.linkname = (tarfile.SYMTYPE if kind == "sym" else tarfile.LNKTYPE), data
                tf.addfile(info)
            elif kind == "dev":
                info.type = tarfile.CHRTYPE
                tf.addfile(info)
            else:
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


EVENTS = [
    {"code": "V4", "title": "Wrong-side driving", "tid": 7, "cls": "Car", "f": 100, "t": 3.3, "view": 0,
     "confidence": 0.91, "details": {"line": "L3"}, "bbox": [1, 2, 3, 4], "path": [[1, 1]] * 50},
    {"code": "V12", "title": "Changed lane without indicator", "tid": 9, "cls": "Car", "f": 200, "t": 6.6, "view": 0,
     "confidence": 0.5, "details": {}, "bbox": [1, 2, 3, 4], "path": []},
    {"code": "V6", "title": "No helmet", "tid": 8, "cls": "Motorbike", "f": 150, "t": 5.0, "view": 0,
     "confidence": 0.7, "details": {}, "bbox": [1, 2, 3, 4], "path": []},
    {"code": "V13", "title": "Wrong way", "tid": 11, "cls": "Bus", "f": 300, "t": 10.0, "view": 0,
     "confidence": 0.8, "details": {}, "bbox": [1, 2, 3, 4], "path": []},
]
PLATES = {"7": {"final": {"text": "DHAKA METRO-GA 22-3473", "confidence": 0.957, "status": "read",
                          "image": "plates/best/7_final.png"}},
          "9": {"final": {"text": "DHAKA METRO-GA 23-4961", "confidence": 0.6, "status": "conflict",
                          "image": "plates/best/9_final.png"}}}


def results_tar(events=EVENTS, plates=PLATES, with_clip=True):
    """A tiny results archive in the layout of the contract's section 7."""
    m = [("run", "dir", None), ("run/meta.json", "file", json.dumps({"fps": 30, "n_frames": 3000}).encode()),
         ("run/rules/events.json", "file", json.dumps({"version": 1, "events": events}).encode()),
         ("run/rules/wrongway_view0.jpg", "file", b"scene"),
         ("run/plates/plates.json", "file", json.dumps(plates).encode()),
         ("run/plates/best/7_final.png", "file", b"plate7"), ("run/plates/best/9_final.png", "file", b"plate9"),
         ("run/report/index.html", "file", b"<html>report</html>")]
    for ev in events:
        stem = f"{ev['code']}_{ev['tid']}_f{ev['f']}"
        m.append((f"run/render/events/{stem}.jpg", "file", f"still-{stem}".encode()))
        if with_clip and ev["code"] != "V12":
            m.append((f"run/render/events/{stem}.mp4", "file", f"clip-{stem}".encode()))
    return tar_bytes(m)


class SignedLinkTests(unittest.TestCase):
    def setUp(self):
        patch = gpu_env()
        patch.start()
        self.addCleanup(patch.stop)

    def link(self, method="GET", path="/api/gpu/jobs/" + "a" * 32 + "/video", now=1_000_000, ttl=3600):
        url = gpu_jobs.signed_url(method, path, ttl=ttl, now=now, base="https://s.test")
        query = dict(p.split("=") for p in url.split("?", 1)[1].split("&"))
        return path, query["exp"], query["sig"]

    def test_a_fresh_link_verifies(self):
        path, exp, sig = self.link()
        self.assertEqual(gpu_jobs.check_link("GET", path, exp, sig, now=1_000_100), "ok")

    def test_every_part_of_the_signature_matters(self):
        path, exp, sig = self.link()
        now = 1_000_100
        self.assertEqual(gpu_jobs.check_link("PUT", path, exp, sig, now=now), "invalid")          # another method
        self.assertEqual(gpu_jobs.check_link("GET", path + "x", exp, sig, now=now), "invalid")    # another path
        self.assertEqual(gpu_jobs.check_link("GET", path, int(exp) + 1, sig, now=now), "invalid")  # a longer life
        flipped = sig[:-1] + ("0" if sig[-1] != "0" else "1")
        self.assertEqual(gpu_jobs.check_link("GET", path, exp, flipped, now=now), "invalid")
        self.assertEqual(gpu_jobs.check_link("GET", path, exp, "", now=now), "invalid")
        self.assertEqual(gpu_jobs.check_link("GET", path, "soon", sig, now=now), "invalid")

    def test_an_expired_link_says_expired_only_if_it_was_really_issued(self):
        path, exp, sig = self.link(ttl=60)
        self.assertEqual(gpu_jobs.check_link("GET", path, exp, sig, now=1_000_061), "expired")
        self.assertEqual(gpu_jobs.check_link("GET", path, int(exp) + 1, sig, now=1_000_061), "invalid")

    def test_a_link_claiming_more_than_twelve_hours_is_not_ours(self):
        path = "/api/gpu/jobs/" + "a" * 32 + "/results"
        exp = 1_000_000 + 13 * 3600
        forged = gpu_jobs.sign("PUT", path, exp)
        self.assertEqual(gpu_jobs.check_link("PUT", path, exp, forged, now=1_000_000), "invalid")

    def test_the_site_never_issues_more_than_twelve_hours(self):
        _, exp, _ = self.link(ttl=10 ** 9)
        self.assertLessEqual(int(exp) - 1_000_000, 12 * 3600)

    def test_head_is_checked_as_get(self):
        path, exp, sig = self.link("GET")
        self.assertEqual(gpu_jobs.check_link("HEAD", path, exp, sig, now=1_000_100), "ok")

    def test_nothing_verifies_without_the_secret(self):
        path, exp, sig = self.link()
        with mock.patch.dict(os.environ, {"GPU_LINK_SECRET": ""}):
            self.assertEqual(gpu_jobs.check_link("GET", path, exp, sig, now=1_000_100), "invalid")
            self.assertEqual(gpu_jobs.check_link("GET", path, exp, "", now=1_000_100), "invalid")

    def test_log_lines_never_carry_a_signature(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            gpu_jobs.log("failed https://site.test/api/gpu/jobs/x/video?exp=123&sig=deadbeef00 and more")
        self.assertNotIn("deadbeef00", out.getvalue())
        self.assertNotIn("exp=123", out.getvalue())


class BundleTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.repo, self.data = Path(self._dir.name) / "repo", Path(self._dir.name) / "data"
        files = {"a/x.py": "x = 1\n", "a/b/y.py": "y = 2\n", "a/.env": "SECRET=1\n", "a/tests/t.py": "t\n",
                 "data/z.py": "z\n", "models/m.pt": "weights", "models/app.db": "db", "serverless/h.py": "h\n",
                 ".env": "KEY=1\n"}
        for rel, text in files.items():
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / rel).write_text(text)
        (self.repo / "serverless" / "bundle_manifest.txt").write_text(
            "a/**/*.py\nmodels/*\nserverless/*.py\n.env\ndata/**/*\na/.env\n../outside\n/etc/passwd\n")

    def test_only_listed_files_and_never_the_forbidden_ones(self):
        self.assertEqual(gpu_jobs.bundle_files(self.repo), ["a/b/y.py", "a/x.py", "models/m.pt", "serverless/h.py"])

    def test_without_a_manifest_the_contracts_default_list_is_used(self):
        (self.repo / "serverless" / "bundle_manifest.txt").unlink()
        self.assertEqual(gpu_jobs.manifest_patterns(self.repo), list(gpu_jobs.DEFAULT_MANIFEST))

    def test_the_tar_is_named_by_its_hash_and_is_the_same_every_time(self):
        first = gpu_jobs.build_bundle(self.data, self.repo)
        self.assertEqual(hashlib.sha256(first["path"].read_bytes()).hexdigest(), first["sha256"])
        self.assertEqual(first["path"].name, first["sha256"] + ".tar")
        with tarfile.open(first["path"]) as tf:
            names = tf.getnames()
            self.assertEqual(names, sorted(names))
            self.assertTrue(all(m.mtime == 0 and m.uid == 0 and m.isfile() for m in tf.getmembers()))
        self.assertEqual(gpu_jobs.build_bundle(self.data, self.repo)["sha256"], first["sha256"])    # from the cache
        for p in self.repo.rglob("*.py"):                                                    # a fresh checkout's mtimes
            os.utime(p, (1, 1))
        self.assertEqual(gpu_jobs.build_bundle(self.data, self.repo)["sha256"], first["sha256"])    # rebuilt, equal

    def test_changed_code_makes_a_new_bundle(self):
        first = gpu_jobs.build_bundle(self.data, self.repo)
        (self.repo / "a" / "x.py").write_text("x = 2\n")
        self.assertNotEqual(gpu_jobs.build_bundle(self.data, self.repo)["sha256"], first["sha256"])

    def test_old_bundles_are_pruned_to_two(self):
        shas = set()
        for n in range(4):
            (self.repo / "a" / "x.py").write_text(f"x = {n + 10}\n")
            shas.add(gpu_jobs.build_bundle(self.data, self.repo)["sha256"])
            time.sleep(0.01)
        self.assertEqual(len(list((self.data / "gpu_bundle").glob("*.tar"))), 2)


class ExtractTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.root = Path(self._dir.name)
        self.dest = self.root / "out"

    def extract(self, members, **kw):
        tar = self.root / "r.tar"
        tar.write_bytes(tar_bytes(members))
        return gpu_jobs.safe_extract(tar, self.dest, **kw)

    def refuse(self, members, **kw):
        with self.assertRaises(gpu_jobs.UnsafeArchive):
            self.extract(members, **kw)
        self.assertFalse((self.root / "evil").exists())
        self.assertFalse((self.root / "evil.txt").exists())

    def test_a_normal_archive_unpacks(self):
        self.extract([("run", "dir", None), ("run/a/b.txt", "file", b"hi"), ("./run/c.txt", "file", b"yo")])
        self.assertEqual((self.dest / "run/a/b.txt").read_bytes(), b"hi")
        self.assertEqual((self.dest / "run/c.txt").read_bytes(), b"yo")

    def test_dot_dot_is_refused(self):
        self.refuse([("run/../../evil.txt", "file", b"x")])
        self.refuse([("../evil.txt", "file", b"x")])

    def test_absolute_paths_are_refused(self):
        self.refuse([("/tmp/evil.txt", "file", b"x")])

    def test_links_are_refused(self):
        self.refuse([("run/link", "sym", "/etc/passwd")])
        self.refuse([("run/hard", "hard", "run/x")])

    def test_special_files_and_odd_names_are_refused(self):
        self.refuse([("run/dev", "dev", None)])
        self.refuse([("run\\evil.txt", "file", b"x")])

    def test_anything_outside_the_run_folder_is_refused(self):
        self.refuse([("other/x.txt", "file", b"x")])

    def test_size_and_count_caps(self):
        self.refuse([("run/a", "file", b"12345"), ("run/b", "file", b"12345")], max_bytes=8)
        self.refuse([("run/a", "file", b"1"), ("run/b", "file", b"1"), ("run/c", "file", b"1")], max_members=2)

    def test_a_file_cannot_be_written_through_an_existing_link(self):
        outside = self.root / "evil"
        outside.mkdir()
        self.dest.mkdir()
        (self.dest / "run").symlink_to(outside)           # as if an earlier unpack had been tampered with
        with self.assertRaises(gpu_jobs.UnsafeArchive):
            self.extract([("run/evil.txt", "file", b"x")])
        self.assertEqual(list(outside.iterdir()), [])


class GpuScratch(tc.StoreScratch):
    """A store and data folder, the GPU settings, a fake Runpod, a stub bundle and a fake reviewer."""

    def setUp(self):
        super().setUp()
        env = gpu_env()
        env.start()
        self.addCleanup(env.stop)
        self.fake = FakeRunpod()
        self.reviewed = []

        def review_job(store, case_ids, data_dir, progress=None, delivery=None):
            self.reviewed.append(list(case_ids))
            if progress:
                progress(f"Qwen review 1/{len(case_ids)}")
            return {"auto_issued": 0, "police": len(case_ids), "total": len(case_ids)}

        self.reviewer = types.SimpleNamespace(review_job=review_job)
        for p in (mock.patch.object(gpu_jobs, "_http", self.fake),
                  mock.patch.object(gpu_jobs, "build_bundle", lambda data_dir, root=None: {
                      "sha256": FAKE_SHA, "bytes": 1, "files": 1, "path": Path(data_dir) / "x.tar"}),
                  mock.patch.dict(sys.modules, {"surveillance.vlm_review": self.reviewer})):
            p.start()
            self.addCleanup(p.stop)
        self.service = gpu_jobs.GpuService(lambda: self.store, lambda: self.root, inline=True)

    def job(self, name="20261106_103754.mp4", data=b"video-bytes", start=datetime(2026, 11, 6, 10, 37, 54),
            extra_rules=()):
        job_id = gpu_jobs.new_job_id()
        folder = gpu_jobs.upload_dir(self.root, job_id)
        folder.mkdir(parents=True)
        (folder / name).write_bytes(data)
        return gpu_jobs.register_job(self.store, self.root, job_id, folder / name, name, None, start, "file name",
                                     extra_rules=extra_rules)

    def put_results(self, job, data=None):
        path = gpu_jobs.results_path(self.root, job["id"])
        path.write_bytes(results_tar() if data is None else data)
        return path

    def fresh(self, job):
        return self.store.gpu_job(job["id"])

    def cases(self, job):
        return self.store.violations(camera_id=self.fresh(job)["camera_id"], order="ASC")


class ImportTests(GpuScratch):
    def importing(self):
        job = self.job()
        self.put_results(job)
        self.store.update_gpu_job(job["id"], status="importing")
        return self.fresh(job)

    def test_one_case_per_event_in_the_listed_rules(self):
        job = self.importing()
        summary = gpu_jobs.import_results(self.store, self.root, job)
        cases = self.cases(job)
        self.assertEqual([c["code"] for c in cases], ["V4", "V12", "V13"])            # V6 is not in GPU_RULES
        self.assertEqual((summary["events"], summary["imported"], summary["skipped"]), (4, 3, {"V6": 1}))
        self.assertEqual(summary["by_code"], {"V4": 1, "V12": 1, "V13": 1})
        self.assertEqual(summary["case_ids"], [c["id"] for c in cases])
        self.assertTrue(all(c["status"] == "pending" for c in cases))

    def test_the_rules_come_from_the_environment(self):
        job = self.importing()
        with mock.patch.dict(os.environ, {"GPU_RULES": "v6, V13"}):
            gpu_jobs.import_results(self.store, self.root, job)
        self.assertEqual([c["code"] for c in self.cases(job)], ["V6", "V13"])

    def test_a_helmet_test_job_also_imports_its_v6_cases(self):
        job = self.job(extra_rules=("V6",))
        self.put_results(job)
        self.store.update_gpu_job(job["id"], status="importing")
        summary = gpu_jobs.import_results(self.store, self.root, self.fresh(job))
        self.assertEqual([c["code"] for c in self.cases(job)], ["V4", "V12", "V6", "V13"])
        self.assertEqual(summary["skipped"], {})
        other = self.importing()                                       # the next job is back to the site's rules
        gpu_jobs.import_results(self.store, self.root, other)
        self.assertNotIn("V6", [c["code"] for c in self.cases(other)])

    def test_the_case_carries_what_the_event_and_the_plate_say(self):
        job = self.importing()
        gpu_jobs.import_results(self.store, self.root, job)
        v4 = self.cases(job)[0]
        self.assertEqual((v4["title"], v4["track_id"], v4["cls"], v4["video_time_s"]), ("Wrong-side driving", 7, "Car", 3.3))
        self.assertEqual(v4["wall_time"], "2026-11-06 10:37:57")                    # the upload's start + 3.3 s
        self.assertEqual((v4["plate_status"], v4["plate_text_en"], v4["plate_conf"]),
                         ("read", "DHAKA METRO-GA 22-3473", 0.957))
        self.assertEqual(v4["plate_text"], "ঢাকা মেট্রো-গ ২২-৩৪৭৩")
        self.assertEqual((v4["details"]["source"], v4["details"]["frame"], v4["details"]["line"]), ("gpu", 100, "L3"))
        self.assertEqual(v4["zone"], "L3")
        self.assertNotIn("path", v4["details"])                                     # the long track stays out of the row

    def test_a_conflicting_or_missing_plate_is_not_guessed(self):
        job = self.importing()
        gpu_jobs.import_results(self.store, self.root, job)
        v12, v13 = self.cases(job)[1:]
        self.assertEqual((v12["plate_status"], v12["plate_text"], v12["plate_text_en"]), ("unreadable", "", ""))
        self.assertEqual(v12["details"]["plate_conflict"]["text"], "DHAKA METRO-GA 23-4961")
        self.assertTrue(v12["plate_img"])                                           # the police can look at it
        self.assertEqual((v13["plate_status"], v13["plate_img"]), ("unreadable", None))

    def test_evidence_is_copied_where_it_outlives_the_clean_up(self):
        job = self.importing()
        gpu_jobs.import_results(self.store, self.root, job)
        v4, v12, v13 = self.cases(job)
        folder = self.root / "evidence" / "gpu" / job["id"]
        self.assertEqual(v4["snapshot"], f"evidence/gpu/{job['id']}/V4_7_f100.jpg")
        self.assertEqual((self.root / v4["snapshot"]).read_bytes(), b"still-V4_7_f100")
        self.assertEqual((self.root / v4["clip"]).read_bytes(), b"clip-V4_7_f100")
        self.assertEqual((self.root / v4["plate_img"]).read_bytes(), b"plate7")
        self.assertIsNone(v12["clip"])                                             # no clip was rendered for it
        self.assertEqual([e["label"] for e in v13["evidence"]], ["scene"])
        self.assertTrue((self.root / v13["evidence"][0]["path"]).is_file())
        self.assertIsNotNone(cit.evidence_file(self.root, v4["snapshot"]))         # the portal's signed links can serve it
        self.assertTrue(folder.is_dir())

    def test_the_run_is_unpacked_for_the_report_and_the_archive_is_removed(self):
        job = self.importing()
        gpu_jobs.import_results(self.store, self.root, job)
        self.assertEqual((self.root / "runs" / job["id"] / "run" / "report" / "index.html").read_bytes(),
                         b"<html>report</html>")
        self.assertFalse(gpu_jobs.results_path(self.root, job["id"]).exists())
        self.assertEqual(self.fresh(job)["result_dir"], f"runs/{job['id']}/run")
        self.assertEqual(len(self.store.runs(self.fresh(job)["camera_id"])), 1)

    def test_importing_again_after_a_crash_does_not_duplicate_cases(self):
        job = self.importing()
        gpu_jobs.import_results(self.store, self.root, job)
        self.put_results(job)
        gpu_jobs.import_results(self.store, self.root, self.fresh(job))
        self.assertEqual(len(self.cases(job)), 3)

    def test_a_damaged_archive_is_refused_by_its_checksum(self):
        job = self.importing()
        self.store.update_gpu_job(job["id"], summary={"results_sha256": "0" * 64})
        with self.assertRaisesRegex(RuntimeError, "damaged"):
            gpu_jobs.import_results(self.store, self.root, self.fresh(job))
        self.assertEqual(self.cases(job), [])

    def test_a_hostile_archive_creates_nothing(self):
        job = self.job()
        self.put_results(job, tar_bytes([("run/rules/events.json", "file", b"{}"), ("run/../../x", "file", b"x")]))
        self.store.update_gpu_job(job["id"], status="importing")
        with self.assertRaisesRegex(RuntimeError, "could not be unpacked"):
            gpu_jobs.import_results(self.store, self.root, self.fresh(job))
        self.assertFalse((self.root / "runs" / job["id"]).exists())

    def test_the_plate_in_bangla(self):
        self.assertEqual(gpu_jobs.plate_bangla("DHAKA METRO-GA 12-3456"), "ঢাকা মেট্রো-গ ১২-৩৪৫৬")
        self.assertEqual(gpu_jobs.plate_bangla("DHAKA-KA 12-3456"), "ঢাকা-ক ১২-৩৪৫৬")
        self.assertEqual(gpu_jobs.plate_bangla("garbage"), "")


class LifecycleTests(GpuScratch):
    def test_one_job_at_runpod_at_a_time_through_to_done(self):
        a, b = self.job(), self.job(name="20261106_110000.mp4")
        self.service.tick()
        self.assertEqual((self.fresh(a)["status"], self.fresh(a)["runpod_job_id"], self.fresh(b)["status"]),
                         ("queued", "rp-1", "uploaded"))
        self.service.tick()                                                          # still in the queue: b waits
        self.assertEqual((len(self.fake.runs()), self.fresh(b)["status"]), (1, "uploaded"))
        self.fake.status["rp-1"] = {"status": "IN_PROGRESS", "output": "stage plates 40%"}
        self.service.tick()
        self.assertEqual((self.fresh(a)["status"], self.fresh(a)["progress"]), ("running", "stage plates 40%"))
        self.assertEqual(len(self.fake.runs()), 1)
        self.put_results(a)
        self.fake.status["rp-1"] = {"status": "COMPLETED", "output": {
            "ok": True, "results_bytes": 1, "worker": {"gpu": "L4", "fps": 40}}}
        self.service.tick()           # a is imported and reviewed; b goes out because the GPU is free again
        done = self.fresh(a)
        self.assertEqual((done["status"], done["worker"]["gpu"], done["error"]), ("done", "L4", ""))
        self.assertEqual((done["summary"]["imported"], done["summary"]["review"]["total"]), (3, 3))
        self.assertEqual(self.reviewed, [done["summary"]["case_ids"]])
        self.assertEqual((self.fresh(b)["status"], self.fresh(b)["runpod_job_id"]), ("queued", "rp-2"))
        self.assertEqual(len(self.fake.runs()), 2)

    def test_what_is_sent_to_runpod(self):
        job = self.job()
        self.service.tick()
        call = self.fake.runs()[0]
        self.assertEqual((call["method"], call["url"]), ("POST", "https://api.runpod.ai/v2/ep123/run"))
        self.assertEqual(call["headers"]["Authorization"], f"Bearer {KEY}")
        self.assertEqual(call["payload"]["policy"], {"executionTimeout": 120 * 60000})
        body = call["payload"]["input"]
        self.assertEqual(body["job_id"], job["id"])
        self.assertEqual(body["opts"], {"rules": ["V4", "V5", "V12", "V13"], "helmet": False, "time_budget_s": 7080})
        self.assertEqual((body["video"]["name"], body["video"]["bytes"]), ("20261106_103754.mp4", 11))
        self.assertEqual(body["bundle"]["sha256"], FAKE_SHA)
        for key, method, path in (("bundle", "GET", f"/api/gpu/bundle/{FAKE_SHA}.tar"),
                                  ("video", "GET", f"/api/gpu/jobs/{job['id']}/video"),
                                  ("results_url", "PUT", f"/api/gpu/jobs/{job['id']}/results")):
            url = body[key]["url"] if isinstance(body[key], dict) else body[key]
            self.assertTrue(url.startswith("https://site.test" + path + "?exp="), url)
            query = dict(p.split("=") for p in url.split("?", 1)[1].split("&"))
            self.assertEqual(gpu_jobs.check_link(method, path, query["exp"], query["sig"]), "ok")
            self.assertLessEqual(int(query["exp"]) - time.time(), 12 * 3600)
        blob = json.dumps(body)
        for secret in (KEY, SECRET, "DASHSCOPE"):
            self.assertNotIn(secret, blob)

    def test_the_timeout_and_budget_follow_the_environment(self):
        self.job()
        with mock.patch.dict(os.environ, {"GPU_JOB_TIMEOUT_MIN": "30", "GPU_RULES": "V4,V6"}):
            self.service.tick()
        call = self.fake.runs()[0]["payload"]
        self.assertEqual(call["policy"]["executionTimeout"], 30 * 60000)
        self.assertEqual((call["input"]["opts"]["time_budget_s"], call["input"]["opts"]["helmet"]), (1680, True))

    def test_nothing_is_sent_until_the_service_is_set_up(self):
        job = self.job()
        with mock.patch.dict(os.environ, {"RUNPOD_API_KEY": ""}):
            self.service.tick()
        self.assertEqual((self.fake.calls, self.fresh(job)["status"]), ([], "uploaded"))

    def test_a_network_hiccup_is_retried_and_a_refused_key_is_not(self):
        job = self.job()
        self.fake.raises = OSError("down")
        self.service.tick()
        self.assertEqual(self.fresh(job)["status"], "uploaded")
        self.assertIn("waiting to reach", self.fresh(job)["progress"])
        self.fake.raises = None
        self.fake.http_status = 401
        self.service.tick()
        j = self.fresh(job)
        self.assertEqual(j["status"], "failed")
        self.assertIn("refused", j["error"])
        self.assertNotIn(KEY, j["error"])

    def test_a_job_that_keeps_failing_to_send_gives_up(self):
        job = self.job()
        self.fake.http_status = 503
        for _ in range(20):
            self.service.tick()
        self.assertEqual(self.fresh(job)["status"], "failed")

    def test_a_missing_video_fails_the_job_instead_of_sending_it(self):
        job = self.job()
        next(gpu_jobs.upload_dir(self.root, job["id"]).iterdir()).unlink()
        self.service.tick()
        self.assertEqual((self.fresh(job)["status"], self.fake.runs()), ("failed", []))

    def test_a_runpod_crash_without_results_is_a_plain_failure_with_its_reason(self):
        job = self.job()
        self.service.tick()
        self.fake.status["rp-1"] = {"status": "FAILED", "error": "CUDA out of memory"}
        self.service.tick()
        self.assertEqual((self.fresh(job)["status"], self.fresh(job)["error"]), ("failed", "CUDA out of memory"))
        self.assertEqual(self.cases(job), [])

    def test_a_handled_failure_with_partial_results_imports_them_and_shows_the_reason(self):
        job = self.job()
        self.service.tick()
        self.put_results(job)
        self.fake.status["rp-1"] = {"status": "COMPLETED", "output": {
            "ok": False, "failure": "plates stage ran out of time", "worker": {"gpu": "L4"}}}
        self.service.tick()
        j = self.fresh(job)
        self.assertEqual((j["status"], j["error"], j["worker"]["gpu"]), ("failed", "plates stage ran out of time", "L4"))
        self.assertTrue(j["summary"]["partial"])
        self.assertEqual(len(self.cases(job)), 3)                                  # the cases are real, and reviewed
        self.assertEqual(len(self.reviewed), 1)

    def test_a_crash_that_still_uploaded_results_is_also_imported(self):
        job = self.job()
        self.service.tick()
        self.put_results(job)
        self.fake.status["rp-1"] = {"status": "FAILED", "error": "handler crashed after upload"}
        self.service.tick()
        self.assertEqual((self.fresh(job)["status"], self.fresh(job)["error"], len(self.cases(job))),
                         ("failed", "handler crashed after upload", 3))

    def test_a_timeout_is_a_failure_too(self):
        job = self.job()
        self.service.tick()
        self.fake.status["rp-1"] = {"status": "TIMED_OUT"}
        self.service.tick()
        self.assertEqual((self.fresh(job)["status"], self.fresh(job)["error"]), ("failed", "The GPU job timed out"))

    def test_finishing_without_results_is_a_failure(self):
        job = self.job()
        self.service.tick()
        self.fake.status["rp-1"] = {"status": "COMPLETED", "output": {"ok": True, "worker": {}}}
        self.service.tick()
        self.assertIn("did not arrive", self.fresh(job)["error"])

    def test_runpod_forgetting_a_job_fails_it(self):
        job = self.job()
        self.service.tick()
        del self.fake.status["rp-1"]
        self.service.tick()
        self.assertEqual(self.fresh(job)["status"], "failed")

    def test_a_missing_reviewer_leaves_the_cases_for_the_police(self):
        job = self.job()
        self.service.tick()
        self.put_results(job)
        self.fake.status["rp-1"] = {"status": "COMPLETED", "output": {"ok": True, "worker": {}}}
        with mock.patch.dict(sys.modules, {"surveillance.vlm_review": None}):
            self.service.tick()
        j = self.fresh(job)
        self.assertEqual((j["status"], len(self.cases(job))), ("done", 3))
        self.assertIn("not available", j["summary"]["review"]["error"])
        self.assertTrue(all(c["status"] == "pending" for c in self.cases(job)))

    def test_a_crashing_reviewer_does_not_lose_the_job(self):
        def boom(*a, **k):
            raise RuntimeError("api down")
        self.reviewer.review_job = boom
        job = self.job()
        self.service.tick()
        self.put_results(job)
        self.fake.status["rp-1"] = {"status": "COMPLETED", "output": {"ok": True, "worker": {}}}
        self.service.tick()
        self.assertEqual((self.fresh(job)["status"], len(self.cases(job))), ("done", 3))

    def test_a_restart_in_the_middle_of_finishing_is_picked_up(self):
        a = self.job()
        self.put_results(a)
        self.store.update_gpu_job(a["id"], status="importing")            # the server died after the results arrived
        self.service.tick()
        self.assertEqual((self.fresh(a)["status"], len(self.cases(a))), ("done", 3))

    def test_reviewing_resumes_with_the_cases_still_unreviewed(self):
        job = self.job()
        self.put_results(job)
        self.store.update_gpu_job(job["id"], status="importing")
        summary = gpu_jobs.import_results(self.store, self.root, self.fresh(job))
        self.store.update_gpu_job(job["id"], status="reviewing", summary={})            # the id list was lost
        self.store.set_vlm(summary["case_ids"][0], "done", {"verdict": "unsure"})
        self.service.tick()
        self.assertEqual(self.reviewed, [summary["case_ids"][1:]])
        self.assertEqual(self.fresh(job)["status"], "done")


class CancelRerunTests(GpuScratch):
    def test_cancelling_a_waiting_job(self):
        job = self.job()
        self.assertEqual(gpu_jobs.cancel_job(self.store, job["id"])["status"], "cancelled")
        self.service.tick()
        self.assertEqual(self.fake.runs(), [])

    def test_cancelling_a_running_job_cancels_it_at_runpod_too(self):
        job = self.job()
        self.service.tick()
        gpu_jobs.cancel_job(self.store, job["id"])
        self.assertEqual(self.fake.cancelled, ["rp-1"])
        self.assertEqual(self.fresh(job)["status"], "cancelled")
        self.service.tick()                                            # the poller does not revive it
        self.assertEqual(self.fresh(job)["status"], "cancelled")

    def test_a_finished_job_cannot_be_cancelled(self):
        job = self.job()
        self.store.update_gpu_job(job["id"], status="done")
        with self.assertRaises(ValueError):
            gpu_jobs.cancel_job(self.store, job["id"])
        with self.assertRaises(LookupError):
            gpu_jobs.cancel_job(self.store, "f" * 32)

    def test_a_rerun_is_a_new_job_with_its_own_camera_and_copy_of_the_video(self):
        job = self.job()
        self.store.update_gpu_job(job["id"], status="failed", error="boom")
        again = gpu_jobs.rerun_job(self.store, self.root, job["id"], 5)
        self.assertNotEqual(again["id"], job["id"])
        self.assertNotEqual(again["camera_id"], job["camera_id"])
        self.assertEqual((again["status"], again["created_by"], again["video_name"]), ("uploaded", 5, job["video_name"]))
        self.assertEqual(self.fresh(job)["status"], "failed")                       # the first job is untouched
        cam = self.store.camera(again["camera_id"])
        self.assertTrue(cam["name"].endswith("(rerun)"))
        self.assertEqual(cam["start_time"], "2026-11-06T10:37:54")
        new_video = gpu_jobs.video_file(self.root, again)
        self.assertEqual(new_video.read_bytes(), b"video-bytes")
        new_video.unlink()                                                           # its own copy: the old one stays
        self.assertIsNotNone(gpu_jobs.video_file(self.root, self.fresh(job)))

    def test_a_rerun_is_refused_while_running_or_after_the_video_is_gone(self):
        job = self.job()
        with self.assertRaises(ValueError):
            gpu_jobs.rerun_job(self.store, self.root, job["id"])
        self.store.update_gpu_job(job["id"], status="done")
        gpu_jobs.remove_job_files(self.root, job["id"])
        with self.assertRaises(FileNotFoundError):
            gpu_jobs.rerun_job(self.store, self.root, job["id"])


class CleanupTests(GpuScratch):
    def old(self, job, days):
        stamp = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
        self.store.update_gpu_job(job["id"], last_used_at=stamp)

    def finished_job(self):
        job = self.job()
        self.put_results(job)
        self.store.update_gpu_job(job["id"], status="importing")
        gpu_jobs.import_results(self.store, self.root, self.fresh(job))
        self.store.update_gpu_job(job["id"], status="done")
        return self.fresh(job)

    def test_files_go_after_three_days_and_evidence_stays(self):
        job = self.finished_job()
        self.old(job, 4)
        self.assertEqual(gpu_jobs.cleanup_expired(self.store, self.root), [job["id"]])
        self.assertFalse(gpu_jobs.upload_dir(self.root, job["id"]).exists())
        self.assertFalse(gpu_jobs.runs_dir(self.root, job["id"]).exists())
        cases = self.cases(job)
        self.assertEqual(len(cases), 3)
        self.assertTrue((self.root / cases[0]["snapshot"]).is_file())
        self.assertTrue((self.root / cases[0]["clip"]).is_file())
        j = self.fresh(job)
        self.assertIsNotNone(j["deleted_at"])
        view = gpu_jobs.job_view(self.store, j)
        self.assertEqual((view["status"], view["report_url"], view["expires_at"]), ("done", None, None))
        self.assertEqual(gpu_jobs.cleanup_expired(self.store, self.root), [])        # once only

    def test_a_job_used_recently_stays_and_using_it_restarts_the_clock(self):
        job = self.finished_job()
        self.old(job, 2)
        self.assertEqual(gpu_jobs.cleanup_expired(self.store, self.root), [])
        self.old(job, 4)
        self.store.touch_gpu_job(job["id"])                                          # somebody opened it
        self.assertEqual(gpu_jobs.cleanup_expired(self.store, self.root), [])
        self.assertTrue(gpu_jobs.upload_dir(self.root, job["id"]).exists())
        self.assertEqual(gpu_jobs.cleanup_expired(self.store, self.root, now=datetime.now() + timedelta(days=3, hours=1)),
                         [job["id"]])

    def test_touching_is_throttled_when_asked(self):
        job = self.job()
        stamp = (datetime.now() - timedelta(seconds=10)).isoformat(timespec="seconds")
        self.store.update_gpu_job(job["id"], last_used_at=stamp)
        self.store.touch_gpu_job(job["id"], min_gap_sec=3600)
        self.assertEqual(self.fresh(job)["last_used_at"], stamp)
        self.store.touch_gpu_job(job["id"], min_gap_sec=1)
        self.assertNotEqual(self.fresh(job)["last_used_at"], stamp)

    def test_a_job_in_progress_is_never_cleaned_but_one_that_never_ran_is_cancelled(self):
        running, waiting = self.job(), self.job(name="20261106_110000.mp4")
        self.store.update_gpu_job(running["id"], status="running")
        self.old(running, 30)
        self.old(waiting, 30)
        self.assertEqual(gpu_jobs.cleanup_expired(self.store, self.root), [waiting["id"]])
        self.assertEqual(self.fresh(waiting)["status"], "cancelled")
        self.assertTrue(gpu_jobs.upload_dir(self.root, running["id"]).exists())

    def test_the_period_comes_from_the_environment(self):
        job = self.finished_job()
        self.old(job, 2)
        with mock.patch.dict(os.environ, {"UPLOAD_TTL_DAYS": "1"}):
            self.assertEqual(gpu_jobs.cleanup_expired(self.store, self.root), [job["id"]])

    def test_deleting_the_camera_takes_the_copied_evidence_with_it(self):
        job = self.finished_job()
        gpu_jobs.forget_camera(self.store, self.root, job["camera_id"])
        self.assertFalse((self.root / "evidence" / "gpu" / job["id"]).exists())
        self.assertFalse(gpu_jobs.upload_dir(self.root, job["id"]).exists())

    def test_the_report_paths_cannot_leave_their_folders(self):
        job = self.finished_job()
        run = self.root / "runs" / job["id"] / "run"
        (run / "report" / "link").symlink_to(self.root / "s.db")
        (self.root / "secret.txt").write_text("no")
        f = lambda area, path: gpu_jobs.run_file(self.root, job["id"], area, path)
        self.assertEqual(f("report", "").name, "index.html")
        self.assertEqual(f("render", "events/V4_7_f100.jpg").name, "V4_7_f100.jpg")
        for area, path in (("report", "../../../secret.txt"), ("report", "/etc/passwd"), ("report", "link"),
                           ("worker.json", "x"), ("tracks", "x"), ("..", "x"), ("report", "a\\b"),
                           ("report", "nothing.html")):
            self.assertIsNone(f(area, path), (area, path))
        self.assertIsNone(gpu_jobs.run_file(self.root, "../" + job["id"], "report", ""))


GOOD_ID = "1AbCdEfGhIjKlMnOpQrStUvWxYz"


class DriveLinkTests(unittest.TestCase):
    def test_every_accepted_form_gives_the_file_id(self):
        for link in (f"https://drive.google.com/file/d/{GOOD_ID}/view?usp=sharing",
                     f"https://drive.google.com/file/d/{GOOD_ID}/view",
                     f"https://drive.google.com/file/u/0/d/{GOOD_ID}/edit",
                     f"https://drive.google.com/open?id={GOOD_ID}",
                     f"https://drive.google.com/open?id={GOOD_ID}&usp=drive_fs",
                     f"https://drive.google.com/uc?id={GOOD_ID}",
                     f"https://drive.google.com/uc?export=download&id={GOOD_ID}",
                     f"https://docs.google.com/uc?export=download&id={GOOD_ID}",
                     f"https://docs.google.com/file/d/{GOOD_ID}/edit",
                     f"  http://drive.google.com/file/d/{GOOD_ID}/view  ",
                     f"https://DRIVE.GOOGLE.COM/file/d/{GOOD_ID}/view"):
            self.assertEqual(gpu_jobs.parse_drive_link(link), GOOD_ID, link)

    def test_a_folder_is_refused(self):
        for link in (f"https://drive.google.com/drive/folders/{GOOD_ID}",
                     f"https://drive.google.com/drive/u/0/folders/{GOOD_ID}?usp=sharing",
                     f"https://drive.google.com/folderview?id={GOOD_ID}"):
            with self.assertRaisesRegex(ValueError, "folder"):
                gpu_jobs.parse_drive_link(link)

    def test_any_other_host_is_refused(self):
        for link in (f"https://evil.example.com/file/d/{GOOD_ID}/view",
                     f"https://drive.google.com.evil.example.com/file/d/{GOOD_ID}/view",
                     f"https://evildrive.google.com/file/d/{GOOD_ID}/view",
                     f"https://drive.google.com@evil.example.com/file/d/{GOOD_ID}/view",
                     f"https://example.com/?u=https://drive.google.com/file/d/{GOOD_ID}/view",
                     f"https://www.dropbox.com/s/{GOOD_ID}/video.mp4?id={GOOD_ID}",
                     f"https://drive.google.com:8443/file/d/{GOOD_ID}/view"):
            with self.assertRaises(ValueError, msg=link):
                gpu_jobs.parse_drive_link(link)

    def test_only_web_links_are_accepted(self):
        for link in (f"ftp://drive.google.com/file/d/{GOOD_ID}/view", f"file:///file/d/{GOOD_ID}", GOOD_ID,
                     f"javascript:alert('drive.google.com/file/d/{GOOD_ID}')", "", "   ", None):
            with self.assertRaises(ValueError, msg=repr(link)):
                gpu_jobs.parse_drive_link(link)

    def test_an_id_that_is_not_a_drive_id_is_refused(self):
        for link in ("https://drive.google.com/file/d/short/view",                                      # under 20 characters
                     "https://drive.google.com/open?id=abc",
                     f"https://drive.google.com/open?id={GOOD_ID}%2F..%2Fx",                          # characters outside the set
                     f"https://drive.google.com/file/d/{GOOD_ID};rm -rf/view",
                     f"https://drive.google.com/open?id={GOOD_ID}&id={GOOD_ID}",                       # ambiguous
                     "https://drive.google.com/open", "https://drive.google.com/",
                     "https://drive.google.com/file/d/" + "a" * 200 + "/view"):
            with self.assertRaises(ValueError, msg=link):
                gpu_jobs.parse_drive_link(link)


class TrimParseTests(unittest.TestCase):
    def test_both_empty_means_the_whole_video(self):
        self.assertIsNone(gpu_jobs.parse_trim("", ""))
        self.assertIsNone(gpu_jobs.parse_trim(None, "  "))

    def test_a_start_and_a_length(self):
        self.assertEqual(gpu_jobs.parse_trim("18", "30"), {"start_s": 18, "duration_s": 30})
        self.assertEqual(gpu_jobs.parse_trim("0", "5"), {"start_s": 0, "duration_s": 5})
        self.assertEqual(gpu_jobs.parse_trim(" 12.5 ", "3600"), {"start_s": 12.5, "duration_s": 3600})

    def test_a_length_alone_means_the_first_seconds_but_a_start_alone_is_refused(self):
        self.assertEqual(gpu_jobs.parse_trim("", "45"), {"start_s": 0, "duration_s": 45})
        with self.assertRaisesRegex(ValueError, "length"):
            gpu_jobs.parse_trim("18", "")

    def test_bad_numbers_and_out_of_range_values_are_refused(self):
        for start, length in (("abc", "30"), ("1", "x"), ("-1", "30"), ("1", "4.9"), ("1", "3601"), ("1", "0"),
                              ("nan", "30"), ("1", "inf"), ("1e9", "30"), ("-0.5", "10")):
            with self.assertRaises(ValueError, msg=(start, length)):
                gpu_jobs.parse_trim(start, length)


class DriveJobTests(GpuScratch):
    def drive_job(self, trim=None, name="Drive 1AbCdE"):
        job_id = gpu_jobs.new_job_id()
        return gpu_jobs.register_job(self.store, self.root, job_id, None, name, 3, None, "", "", "Gulshan",
                                     drive_id=GOOD_ID, trim=trim)

    def test_a_helmet_test_job_runs_the_helmet_stage_and_wants_v6(self):
        job = gpu_jobs.register_job(self.store, self.root, gpu_jobs.new_job_id(), None, "x", 3, None, "", "", "",
                                    drive_id=GOOD_ID, extra_rules=("v6", "V6"))
        self.assertEqual(job["extra_rules"], ["V6"])
        opts = gpu_jobs.build_input(self.store, self.root, job)["opts"]
        self.assertTrue(opts["helmet"])
        self.assertEqual(opts["rules"], gpu_jobs.gpu_rules() + ["V6"])
        plain = gpu_jobs.build_input(self.store, self.root, self.drive_job())["opts"]
        self.assertEqual((plain["helmet"], plain["rules"]), (False, gpu_jobs.gpu_rules()))
        self.assertEqual(gpu_jobs.job_view(self.store, job)["extra_rules"], ["V6"])
        self.assertEqual(gpu_jobs.job_view(self.store, self.drive_job())["extra_rules"], [])

    def test_only_test_rules_can_be_switched_on_for_one_job(self):
        cameras = len(self.store.cameras()) if hasattr(self.store, "cameras") else None
        with self.assertRaises(ValueError):
            gpu_jobs.register_job(self.store, self.root, gpu_jobs.new_job_id(), None, "x", 3, None, "", "", "",
                                  drive_id=GOOD_ID, extra_rules=("V9",))
        if cameras is not None:
            self.assertEqual(len(self.store.cameras()), cameras)        # refused before anything was made

    def test_running_a_helmet_test_again_keeps_the_helmet_test(self):
        job = gpu_jobs.register_job(self.store, self.root, gpu_jobs.new_job_id(), None, "x", 3, None, "", "", "",
                                    drive_id=GOOD_ID, extra_rules=("V6",))
        self.store.update_gpu_job(job["id"], status="done")
        self.assertEqual(gpu_jobs.rerun_job(self.store, self.root, job["id"])["extra_rules"], ["V6"])

    def test_a_drive_job_has_no_video_on_the_site(self):
        job = self.drive_job({"start_s": 18, "duration_s": 30})
        self.assertEqual((job["video_source"], job["drive_id"], job["video_path"], job["video_bytes"]),
                         ("drive", GOOD_ID, None, 0))
        self.assertEqual(job["trim"], {"start_s": 18, "duration_s": 30})
        self.assertIsNone(gpu_jobs.video_file(self.root, job))
        self.assertFalse(gpu_jobs.upload_dir(self.root, job["id"]).exists())
        cam = self.store.camera(job["camera_id"])
        self.assertEqual((cam["kind"], cam["settings"]["analysis"], cam["name"]), ("file", "gpu", "Drive 1AbCdE"))

    def test_the_worker_gets_the_drive_id_and_the_slice_instead_of_a_video_link(self):
        job = self.drive_job({"start_s": 18, "duration_s": 30})
        self.service.tick()
        self.assertEqual(self.fresh(job)["status"], "queued")                       # no video file was needed to send it
        body = self.fake.runs()[0]["payload"]["input"]
        self.assertEqual(body["video"], {"drive_id": GOOD_ID, "name": "Drive 1AbCdE"})
        self.assertEqual(body["opts"]["trim"], {"start_s": 18, "duration_s": 30})
        self.assertNotIn(f"/api/gpu/jobs/{job['id']}/video", json.dumps(body))      # nothing to fetch from the site
        self.assertIn(f"/api/gpu/jobs/{job['id']}/results?exp=", body["results_url"])

    def test_an_uploaded_job_without_a_slice_sends_no_trim_and_with_one_sends_it(self):
        plain, sliced = self.job(), self.job(name="20261106_110000.mp4")
        self.store.update_gpu_job(plain["id"], status="done")
        self.service.tick()
        self.assertEqual(self.store.gpu_job(sliced["id"])["status"], "queued")
        self.assertNotIn("trim", gpu_jobs.build_input(self.store, self.root, plain)["opts"])
        with_trim = {**self.fresh(sliced), "trim": {"start_s": 1.5, "duration_s": 20}}
        body = gpu_jobs.build_input(self.store, self.root, with_trim)
        self.assertEqual(body["opts"]["trim"], {"start_s": 1.5, "duration_s": 20})
        self.assertEqual(body["video"]["bytes"], 11)                                 # an upload still sends its signed link
        self.assertIn("exp=", body["video"]["url"])

    def test_the_job_json_shows_the_source_and_the_slice(self):
        job = self.drive_job({"start_s": 0, "duration_s": 60})
        view = gpu_jobs.job_view(self.store, job)
        self.assertEqual((view["video_source"], view["trim"]), ("drive", {"start_s": 0, "duration_s": 60}))
        self.assertNotIn("drive_id", view)
        self.assertEqual(gpu_jobs.job_view(self.store, job, detail=True)["drive_id"], GOOD_ID)
        plain = gpu_jobs.job_view(self.store, self.job())
        self.assertEqual((plain["video_source"], plain["trim"]), ("upload", None))

    def test_the_clean_up_only_has_run_files_to_remove(self):
        job = self.drive_job()
        gpu_jobs.runs_dir(self.root, job["id"]).mkdir(parents=True)
        (gpu_jobs.runs_dir(self.root, job["id"]) / "x").write_text("run")
        self.store.update_gpu_job(job["id"], status="done",
                                  last_used_at=(datetime.now() - timedelta(days=4)).isoformat(timespec="seconds"))
        self.assertEqual(gpu_jobs.cleanup_expired(self.store, self.root), [job["id"]])
        self.assertFalse(gpu_jobs.runs_dir(self.root, job["id"]).exists())
        self.assertIsNotNone(self.fresh(job)["deleted_at"])

    def test_a_rerun_downloads_again_with_the_same_slice_even_after_the_clean_up(self):
        job = self.drive_job({"start_s": 18, "duration_s": 30})
        self.store.update_gpu_job(job["id"], status="done", deleted_at="2026-11-01T00:00:00")
        again = gpu_jobs.rerun_job(self.store, self.root, job["id"], 7)
        self.assertEqual((again["video_source"], again["drive_id"], again["trim"], again["status"]),
                         ("drive", GOOD_ID, {"start_s": 18, "duration_s": 30}, "uploaded"))
        self.assertNotEqual((again["id"], again["camera_id"]), (job["id"], job["camera_id"]))
        self.assertTrue(self.store.camera(again["camera_id"])["name"].endswith("(rerun)"))

    def test_a_rerun_of_an_upload_keeps_its_slice(self):
        job = self.job()
        self.store.update_gpu_job(job["id"], status="failed")
        with_trim = gpu_jobs.register_job(self.store, self.root, "9" * 32, None, "x", None, None, "", "", "",
                                          drive_id=GOOD_ID, trim={"start_s": 3, "duration_s": 9})
        self.store.update_gpu_job(with_trim["id"], status="done")
        self.assertEqual(gpu_jobs.rerun_job(self.store, self.root, with_trim["id"])["trim"], {"start_s": 3, "duration_s": 9})
        # and an uploaded video's slice, set when it was registered
        folder = gpu_jobs.upload_dir(self.root, "8" * 32)
        folder.mkdir(parents=True)
        (folder / "v.mp4").write_bytes(b"v")
        up = gpu_jobs.register_job(self.store, self.root, "8" * 32, folder / "v.mp4", "v.mp4", None, None, "", "", "",
                                   trim={"start_s": 2, "duration_s": 10})
        self.store.update_gpu_job(up["id"], status="done")
        self.assertEqual(gpu_jobs.rerun_job(self.store, self.root, up["id"])["trim"], {"start_s": 2, "duration_s": 10})

    def test_an_older_database_gets_the_new_columns(self):
        import sqlite3
        from surveillance.store import Store, SCHEMA
        path = self.root / "old.db"
        old_schema = SCHEMA.replace("""    video_source TEXT NOT NULL DEFAULT 'upload',   -- upload (saved on the site) or drive (the worker downloads it)
    drive_id TEXT DEFAULT '',           -- the Google Drive file id, for video_source 'drive'
    trim TEXT DEFAULT '',               -- JSON {"start_s", "duration_s"}: the slice to analyse; empty = whole video
""", "")
        self.assertNotEqual(old_schema, SCHEMA)
        db = sqlite3.connect(path)
        db.executescript(old_schema)
        db.execute("INSERT INTO gpu_jobs (id, status, created_at, updated_at, last_used_at) VALUES ('a', 'done', 'n', 'n', 'n')")
        db.commit()
        db.close()
        store = Store(path)
        self.addCleanup(store.db.close)
        job = store.gpu_job("a")
        self.assertEqual((job["video_source"], job["drive_id"], job["trim"]), ("upload", "", None))


# ---------------------------------------------------------------- the routes

def multipart(fields, files):
    """A multipart/form-data body: ({name: text}, {name: (filename, bytes)}) -> (content type, body)."""
    boundary = "----gputest"
    out = b""
    for k, v in fields.items():
        out += f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
    for k, (fn, data) in files.items():
        out += (f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"; filename="{fn}"\r\n'
                "Content-Type: application/octet-stream\r\n\r\n").encode() + data + b"\r\n"
    return f"multipart/form-data; boundary={boundary}", out + f"--{boundary}--\r\n".encode()


class RouteTests(tc.ServerScratch):
    def setUp(self):
        super().setUp()
        env = gpu_env()
        env.start()
        self.addCleanup(env.stop)
        for p in (mock.patch.object(self.srv.storage.storage, "ingest_paused", lambda: False),
                  mock.patch.object(gpu_jobs, "_http", FakeRunpod())):
            p.start()
            self.addCleanup(p.stop)
        self.job = self.make_job()

    def make_job(self, name="20261106_103754.mp4", data=b"0123456789"):
        job_id = gpu_jobs.new_job_id()
        folder = gpu_jobs.upload_dir(self.root, job_id)
        folder.mkdir(parents=True)
        (folder / name).write_bytes(data)
        return gpu_jobs.register_job(self.store, self.root, job_id, folder / name, name, None,
                                     datetime(2026, 11, 6, 10, 37, 54), "file name")

    def link(self, method, path, **kw):
        return gpu_jobs.signed_url(method, path, base="", **kw)

    def raw(self, method, url, body=b"", headers=None):
        return tc.asgi_call(self.srv.app, method, url, headers or {}, body)

    @property
    def video_path(self):
        return f"/api/gpu/jobs/{self.job['id']}/video"

    # -- the signed worker routes
    def test_the_video_is_served_to_a_valid_link_without_a_session(self):
        status, headers, body = self.raw("GET", self.link("GET", self.video_path))
        self.assertEqual((status, body, headers["accept-ranges"]), (200, b"0123456789", "bytes"))
        self.assertEqual(headers["cache-control"], "no-store")

    def test_the_video_supports_ranges(self):
        url = self.link("GET", self.video_path)
        status, headers, body = self.raw("GET", url, headers={"range": "bytes=2-5"})
        self.assertEqual((status, body, headers["content-range"]), (206, b"2345", "bytes 2-5/10"))
        status, headers, body = self.raw("GET", url, headers={"range": "bytes=7-"})
        self.assertEqual((status, body, headers["content-range"]), (206, b"789", "bytes 7-9/10"))
        status, _, body = self.raw("GET", url, headers={"range": "bytes=-3"})
        self.assertEqual((status, body), (206, b"789"))
        status, headers, _ = self.raw("GET", url, headers={"range": "bytes=50-60"})
        self.assertEqual((status, headers["content-range"]), (416, "bytes */10"))
        status, _, body = self.raw("GET", url, headers={"range": "bytes=0-1,4-5"})        # several: served whole
        self.assertEqual((status, body), (200, b"0123456789"))

    def test_head_gives_the_size_and_no_body(self):
        status, headers, body = self.raw("HEAD", self.link("GET", self.video_path))
        self.assertEqual((status, headers["content-length"], body), (200, "10", b""))

    def test_a_forged_wrong_method_or_expired_link_is_refused(self):
        url = self.link("GET", self.video_path)
        path, query = url.split("?")
        self.assertEqual(self.raw("GET", path)[0], 403)                                   # no signature at all
        self.assertEqual(self.raw("GET", path + "?exp=9999999999&sig=" + "0" * 64)[0], 403)
        self.assertEqual(self.raw("GET", url[:-1] + ("0" if url[-1] != "0" else "1"))[0], 403)
        self.assertEqual(self.raw("GET", self.link("PUT", self.video_path))[0], 403)      # a link for another method
        other = f"/api/gpu/jobs/{self.make_job()['id']}/video"
        self.assertEqual(self.raw("GET", other + "?" + query)[0], 403)                    # a link for another job
        self.assertEqual(self.raw("GET", self.link("GET", self.video_path, now=time.time() - 7200, ttl=60))[0], 410)

    def test_an_unknown_job_or_a_malformed_path_gets_no_hint(self):
        ghost = f"/api/gpu/jobs/{'e' * 32}/video"
        self.assertEqual(self.raw("GET", self.link("GET", ghost))[0], 404)
        self.assertEqual(self.raw("GET", "/api/gpu/jobs/not-a-job/video")[0], 401)       # not a signed shape: needs a session

    def test_the_video_of_a_cleaned_up_job_is_gone(self):
        gpu_jobs.remove_job_files(self.root, self.job["id"])
        self.assertEqual(self.raw("GET", self.link("GET", self.video_path))[0], 410)

    def test_the_bundle_is_served_by_its_name(self):
        (self.root / "gpu_bundle").mkdir()
        (self.root / "gpu_bundle" / f"{FAKE_SHA}.tar").write_bytes(b"bundle-bytes")
        path = f"/api/gpu/bundle/{FAKE_SHA}.tar"
        self.assertEqual(self.raw("GET", self.link("GET", path))[2], b"bundle-bytes")
        self.assertEqual(self.raw("GET", path)[0], 403)
        missing = f"/api/gpu/bundle/{'12' * 32}.tar"
        self.assertEqual(self.raw("GET", self.link("GET", missing))[0], 404)

    def put(self, data, job=None, **kw):
        job = job or self.job
        return self.raw("PUT", self.link("PUT", f"/api/gpu/jobs/{job['id']}/results"), data, kw.get("headers"))

    def test_results_are_streamed_to_disk_with_their_checksum(self):
        self.store.update_gpu_job(self.job["id"], status="running")
        status, _, body = self.put(b"R" * 5000)
        out = json.loads(body)
        self.assertEqual((status, out["ok"], out["bytes"], out["sha256"]), (200, True, 5000, hashlib.sha256(b"R" * 5000).hexdigest()))
        self.assertEqual(gpu_jobs.results_path(self.root, self.job["id"]).read_bytes(), b"R" * 5000)
        self.assertEqual(list(gpu_jobs.upload_dir(self.root, self.job["id"]).glob("*.part")), [])

    def test_results_are_refused_for_a_job_that_is_not_waiting_for_them(self):
        self.assertEqual(self.put(b"x")[0], 409)                                          # still 'uploaded'
        self.store.update_gpu_job(self.job["id"], status="cancelled")
        self.assertEqual(self.put(b"x")[0], 409)
        self.assertFalse(gpu_jobs.results_path(self.root, self.job["id"]).exists())

    def test_results_need_a_valid_signature(self):
        self.store.update_gpu_job(self.job["id"], status="running")
        status, _, _ = self.raw("PUT", f"/api/gpu/jobs/{self.job['id']}/results", b"x")
        self.assertEqual(status, 403)
        status, _, _ = self.raw("PUT", self.link("GET", f"/api/gpu/jobs/{self.job['id']}/results"), b"x")
        self.assertEqual(status, 403)

    def test_results_over_the_cap_are_cut_off_and_leave_nothing(self):
        self.store.update_gpu_job(self.job["id"], status="running")
        with mock.patch.object(gpu_jobs, "RESULTS_MAX_BYTES", 10):
            self.assertEqual(self.put(b"x" * 20)[0], 413)                                 # found out while streaming
            self.assertEqual(self.put(b"x", headers={"content-length": "999"})[0], 413)   # declared up front
        folder = gpu_jobs.upload_dir(self.root, self.job["id"])
        self.assertEqual([p.name for p in folder.iterdir()], ["20261106_103754.mp4"])

    def test_an_empty_results_upload_is_refused(self):
        self.store.update_gpu_job(self.job["id"], status="running")
        self.assertEqual(self.put(b"")[0], 400)

    # -- uploading and looking at jobs
    def upload(self, who, filename="20261106_103754.mp4", data=b"fake-video", **fields):
        ctype, body = multipart({"name": "Gulshan 2", "location": "Gulshan", **fields}, {"file": (filename, data)})
        return tc.asgi_call(self.srv.app, "POST", "/api/gpu/jobs", {**who, "content-type": ctype}, body)

    def test_an_admin_uploads_a_video_and_it_waits_for_the_gpu(self):
        status, _, body = self.upload(self.boss)
        out = json.loads(body)
        self.assertEqual((status, out["status"], out["video_name"], out["video_bytes"]), (200, "uploaded", "20261106_103754.mp4", 10))
        job = self.store.gpu_job(out["id"])
        self.assertEqual(gpu_jobs.video_file(self.root, job).read_bytes(), b"fake-video")
        cam = self.store.camera(job["camera_id"])
        self.assertEqual((cam["name"], cam["kind"], cam["settings"]["analysis"], cam["settings"]["gpu_job_id"]),
                         ("Gulshan 2", "file", "gpu", out["id"]))
        self.assertEqual(cam["start_time"], "2026-11-06T10:37:54")                        # read from the file name
        self.assertNotIn("runpod", json.dumps(out).lower())

    def test_only_an_admin_may_upload_and_only_videos(self):
        self.assertEqual(self.upload(self.ctrl)[0], 403)
        self.assertEqual(self.upload(self.drv)[0], 403)
        self.assertEqual(self.raw("POST", "/api/gpu/jobs")[0], 401)
        self.assertEqual(self.upload(self.boss, filename="notes.txt")[0], 400)
        status, _, body = self.upload(self.boss, data=b"")
        self.assertEqual(status, 400)
        self.assertEqual(len(list((self.root / "uploads").iterdir())), 1)                # only setUp's job: nothing left over

    def test_an_upload_says_what_is_missing_when_the_service_is_not_set_up(self):
        with mock.patch.dict(os.environ, {"RUNPOD_API_KEY": ""}):
            status, _, body = self.upload(self.boss)
        self.assertEqual(status, 503)
        self.assertIn("RUNPOD_API_KEY", json.loads(body)["detail"])
        self.assertNotIn(KEY, body.decode())

    def test_a_bad_start_time_is_a_400_and_a_given_one_wins(self):
        self.assertEqual(self.upload(self.boss, start_time="yesterday")[0], 400)
        out = json.loads(self.upload(self.boss, start_time="2026-01-02T03:04:05")[2])
        self.assertEqual(self.store.camera(self.store.gpu_job(out["id"])["camera_id"])["start_time"], "2026-01-02T03:04:05")

    def post_form(self, who, **fields):
        ctype, body = multipart(fields, {})
        status, _, out = tc.asgi_call(self.srv.app, "POST", "/api/gpu/jobs", {**who, "content-type": ctype}, body)
        return status, json.loads(out)

    def test_the_helmet_box_switches_the_helmet_test_on_for_that_job_only(self):
        link = f"https://drive.google.com/file/d/{GOOD_ID}/view?usp=sharing"
        status, out = self.post_form(self.boss, drive_url=link, helmet="1")
        self.assertEqual((status, out["extra_rules"]), (200, ["V6"]))
        status, out = self.post_form(self.boss, drive_url=link)
        self.assertEqual((status, out["extra_rules"]), (200, []))

    def test_a_drive_link_makes_a_job_with_no_video_on_the_site(self):
        before = set((self.root / "uploads").iterdir())
        status, out = self.post_form(self.boss, drive_url=f"https://drive.google.com/file/d/{GOOD_ID}/view?usp=sharing",
                                     location="Gulshan")
        self.assertEqual((status, out["status"], out["video_source"], out["drive_id"], out["trim"]),
                         (200, "uploaded", "drive", GOOD_ID, None))
        self.assertEqual(out["video_name"], "Drive 1AbCdE")
        self.assertEqual(set((self.root / "uploads").iterdir()), before)                  # nothing was saved
        job = self.store.gpu_job(out["id"])
        self.assertEqual((job["video_path"], job["video_bytes"]), (None, 0))
        self.assertEqual(self.store.camera(job["camera_id"])["source"], f"drive:{GOOD_ID}")

    def test_a_name_is_used_and_its_recording_time_read(self):
        status, out = self.post_form(self.boss, drive_url=f"https://drive.google.com/open?id={GOOD_ID}",
                                     name="20261116_141252.mp4")
        self.assertEqual((status, out["video_name"]), (200, "20261116_141252.mp4"))
        cam = self.store.camera(self.store.gpu_job(out["id"])["camera_id"])
        self.assertEqual((cam["name"], cam["start_time"]), ("20261116_141252.mp4", "2026-11-16T14:12:52"))

    def test_exactly_one_of_a_file_or_a_link(self):
        link = f"https://drive.google.com/file/d/{GOOD_ID}/view"
        self.assertEqual(self.post_form(self.boss)[0], 400)                               # neither
        ctype, body = multipart({"drive_url": link}, {"file": ("20261106_103754.mp4", b"video")})
        status, _, _ = tc.asgi_call(self.srv.app, "POST", "/api/gpu/jobs", {**self.boss, "content-type": ctype}, body)
        self.assertEqual(status, 400)                                                     # both
        self.assertEqual(len(self.store.gpu_jobs()), 1)                                   # only setUp's job exists

    def test_bad_links_are_a_400_with_the_reason_and_make_no_job(self):
        for link, word in ((f"https://drive.google.com/drive/folders/{GOOD_ID}", "folder"),
                           (f"https://evil.example.com/file/d/{GOOD_ID}/view", "drive.google.com"),
                           ("https://drive.google.com/file/d/short/view", "file id"), ("not a link", "link")):
            status, out = self.post_form(self.boss, drive_url=link)
            self.assertEqual(status, 400, link)
            self.assertIn(word, out["detail"])
        self.assertEqual(len(self.store.gpu_jobs()), 1)

    def test_only_an_admin_may_send_a_drive_link(self):
        link = f"https://drive.google.com/file/d/{GOOD_ID}/view"
        self.assertEqual(self.post_form(self.ctrl, drive_url=link)[0], 403)
        self.assertEqual(self.post_form(self.drv, drive_url=link)[0], 403)
        with mock.patch.dict(os.environ, {"RUNPOD_API_KEY": ""}):
            self.assertEqual(self.post_form(self.boss, drive_url=link)[0], 503)

    def test_the_slice_is_validated_stored_shown_and_sent(self):
        link = f"https://drive.google.com/file/d/{GOOD_ID}/view"
        for fields in ({"start_s": "x", "duration_s": "30"}, {"start_s": "-1", "duration_s": "30"},
                       {"start_s": "5", "duration_s": ""}, {"start_s": "5", "duration_s": "4"},
                       {"start_s": "5", "duration_s": "3601"}):
            status, out = self.post_form(self.boss, drive_url=link, **fields)
            self.assertEqual(status, 400, fields)
            self.assertTrue(out["detail"])
        status, out = self.post_form(self.boss, drive_url=link, start_s="18", duration_s="30")
        self.assertEqual((status, out["trim"]), (200, {"start_s": 18, "duration_s": 30}))
        self.assertEqual(self.get_json(f"/api/gpu/jobs/{out['id']}", self.ctrl)[1]["trim"], {"start_s": 18, "duration_s": 30})
        self.assertIn(out["id"], [j["id"] for j in self.get_json("/api/gpu/jobs", self.ctrl)[1]["items"]])
        self.store.update_gpu_job(self.job["id"], status="done")                          # the GPU is free: the new one goes
        service = gpu_jobs.GpuService(lambda: self.store, lambda: self.root, inline=True)
        with mock.patch.object(gpu_jobs, "build_bundle", lambda d, root=None: {"sha256": FAKE_SHA, "bytes": 1, "files": 1,
                                                                               "path": Path(d) / "x.tar"}):
            service.tick()
        sent = gpu_jobs._http.calls[0]["payload"]["input"]
        self.assertEqual((sent["video"], sent["opts"]["trim"]), ({"drive_id": GOOD_ID, "name": "Drive 1AbCdE"},
                                                                  {"start_s": 18, "duration_s": 30}))

    def test_an_uploaded_video_can_be_sliced_too_and_a_rerun_keeps_it(self):
        status, _, body = self.upload(self.boss, start_s="2", duration_s="10")
        out = json.loads(body)
        self.assertEqual((status, out["trim"]), (200, {"start_s": 2, "duration_s": 10}))
        self.store.update_gpu_job(out["id"], status="failed")
        status, again = self.post_json(f"/api/gpu/jobs/{out['id']}/rerun", self.boss)
        self.assertEqual((status, again["trim"]), (200, {"start_s": 2, "duration_s": 10}))
        status, _, body = self.upload(self.boss, start_s="2", duration_s="1")
        self.assertEqual(status, 400)
        self.assertEqual(len(list((self.root / "uploads").iterdir())), 3)                 # setUp's, the upload, its rerun

    def test_a_drive_jobs_video_route_gives_nothing(self):
        _, out = self.post_form(self.boss, drive_url=f"https://drive.google.com/file/d/{GOOD_ID}/view")
        self.assertEqual(self.raw("GET", self.link("GET", f"/api/gpu/jobs/{out['id']}/video"))[0], 404)

    def test_staff_see_jobs_and_nobody_else(self):
        for who in (self.boss, self.ctrl):
            status, body = self.get_json("/api/gpu/jobs", who)
            self.assertEqual((status, [j["id"] for j in body["items"]], body["ttl_days"]), (200, [self.job["id"]], 3))
        self.assertEqual(self.call("GET", "/api/gpu/jobs", self.drv)[0], 403)
        self.assertEqual(self.call("GET", "/api/gpu/jobs")[0], 401)
        self.assertEqual(self.call("GET", f"/api/gpu/jobs/{self.job['id']}", self.drv)[0], 403)

    def test_opening_a_job_restarts_its_clock_and_listing_does_not(self):
        old = (datetime.now() - timedelta(days=2)).isoformat(timespec="seconds")
        self.store.update_gpu_job(self.job["id"], last_used_at=old)
        self.call("GET", "/api/gpu/jobs", self.ctrl)
        self.assertEqual(self.store.gpu_job(self.job["id"])["last_used_at"], old)
        status, body = self.get_json(f"/api/gpu/jobs/{self.job['id']}", self.ctrl)
        self.assertEqual(status, 200)
        self.assertIn("worker", body)
        self.assertGreater(self.store.gpu_job(self.job["id"])["last_used_at"], old)
        self.assertEqual(self.call("GET", "/api/gpu/jobs/" + "f" * 32, self.ctrl)[0], 404)

    def test_cancel_and_rerun_are_for_admins(self):
        self.assertEqual(self.call("POST", f"/api/gpu/jobs/{self.job['id']}/cancel", self.ctrl)[0], 403)
        self.assertEqual(self.call("POST", f"/api/gpu/jobs/{self.job['id']}/rerun", self.ctrl)[0], 403)
        status, body = self.post_json(f"/api/gpu/jobs/{self.job['id']}/cancel", self.boss)
        self.assertEqual((status, body["status"]), (200, "cancelled"))
        self.assertEqual(self.call("POST", f"/api/gpu/jobs/{self.job['id']}/cancel", self.boss)[0], 409)
        status, body = self.post_json(f"/api/gpu/jobs/{self.job['id']}/rerun", self.boss)
        self.assertEqual((status, body["status"]), (200, "uploaded"))
        self.assertNotEqual(body["id"], self.job["id"])

    # -- the report
    def put_run(self):
        run = self.root / "runs" / self.job["id"] / "run"
        for rel, data in (("report/index.html", b"<html>r</html>"), ("report/thumbs/a.jpg", b"thumb"),
                          ("render/events/V4_7_f100.mp4", b"clip"), ("worker.json", b"{}"), ("tracks.jsonl", b"x")):
            (run / rel).parent.mkdir(parents=True, exist_ok=True)
            (run / rel).write_bytes(data)
        return run

    def test_staff_open_the_report_and_the_files_it_links_to(self):
        self.put_run()
        base = f"/runs/{self.job['id']}"
        for who in (self.ctrl, self.boss):
            self.assertEqual(self.call("GET", base + "/report/", who)[2], b"<html>r</html>")
            self.assertEqual(self.call("GET", base + "/report/thumbs/a.jpg", who)[2], b"thumb")
            self.assertEqual(self.call("GET", base + "/render/events/V4_7_f100.mp4", who)[2], b"clip")
        status, headers, _ = self.call("GET", base + "/report", self.ctrl)
        self.assertEqual((status, headers["location"]), (307, base + "/report/"))

    def test_the_report_needs_staff_and_stays_in_its_folders(self):
        self.put_run()
        (self.root / "surveillance.db").write_bytes(b"every plate in the city")
        base = f"/runs/{self.job['id']}"
        self.assertEqual(self.call("GET", base + "/report/")[0], 401)
        self.assertEqual(self.call("GET", base + "/report/", self.drv)[0], 403)
        for path in ("/report/../../../../surveillance.db", "/report/..%2f..%2fx", "/worker.json/x", "/tracks.jsonl/x",
                     "/report/missing.html", "/other/index.html"):
            self.assertEqual(self.call("GET", base + path, self.ctrl)[0], 404, path)
        self.assertEqual(self.call("GET", "/runs/not-a-job/report/", self.ctrl)[0], 404)

    def test_opening_the_report_restarts_the_clock(self):
        self.put_run()
        old = (datetime.now() - timedelta(days=2)).isoformat(timespec="seconds")
        self.store.update_gpu_job(self.job["id"], last_used_at=old)
        self.call("GET", f"/runs/{self.job['id']}/report/", self.ctrl)
        self.assertGreater(self.store.gpu_job(self.job["id"])["last_used_at"], old)

    # -- the worker's own files
    def test_the_worker_files_are_public_and_404_when_absent(self):
        for name in ("start.sh", "handler.py"):
            src = Path(self.srv.ROOT) / "serverless" / name
            if src.is_file():
                status, _, body = self.call("GET", f"/worker/{name}")
                self.assertEqual((status, body), (200, src.read_bytes()), name)
        with mock.patch.object(self.srv, "ROOT", self.root):                              # a checkout without serverless/
            self.assertEqual(self.call("GET", "/worker/start.sh")[0], 404)
            self.assertEqual(self.call("GET", "/worker/handler.py")[0], 404)
        self.assertEqual(self.call("GET", "/worker/secrets.env")[0], 404)

    # -- the old CPU analysis
    def test_the_cpu_routes_answer_410_once_the_backend_is_runpod(self):
        cid = self.store.add_camera("Lab", "file", "v.mp4")
        ctype, body = multipart({"name": "x"}, {"file": ("20261106_103754.mp4", b"video")})
        sites_ctype, sites_body = multipart({"name": "x"}, {"files": ("20261106_103754.mp4", b"video")})
        with mock.patch.dict(os.environ, {"ANALYSIS_BACKEND": "runpod"}):
            for method, path, who, headers, data in (
                    ("POST", f"/api/cameras/{cid}/start", self.ctrl, {}, b""),
                    ("POST", f"/api/cameras/{cid}/auto-zones", self.boss, {"content-type": "application/json"}, b"{}"),
                    ("POST", "/api/cameras/upload", self.boss, {"content-type": ctype}, body),
                    ("POST", "/api/sites/upload", self.boss, {"content-type": sites_ctype}, sites_body)):
                status, _, out = tc.asgi_call(self.srv.app, method, path, {**who, **headers}, data)
                self.assertEqual(status, 410, path)
                self.assertIn("/api/gpu/jobs", json.loads(out)["detail"])
        status, _, _ = self.call("POST", f"/api/cameras/{cid}/start", self.ctrl)
        self.assertEqual(status, 400)                                                      # unchanged without the setting

    def test_meta_says_where_analysis_runs(self):
        self.assertEqual(self.get_json("/api/meta", self.ctrl)[1]["analysis_backend"], "local")
        with mock.patch.dict(os.environ, {"ANALYSIS_BACKEND": "runpod"}):
            body = self.get_json("/api/meta", self.ctrl)[1]
        self.assertEqual((body["analysis_backend"], body["gpu_configured"]), ("runpod", True))

    def test_a_gpu_camera_is_never_started_here_and_deleting_it_cleans_up(self):
        self.assertEqual(self.call("POST", f"/api/cameras/{self.job['camera_id']}/start", self.ctrl)[0], 409)
        folder = gpu_jobs.upload_dir(self.root, self.job["id"])
        evidence = self.root / "evidence" / "gpu" / self.job["id"]
        evidence.mkdir(parents=True)
        self.assertEqual(self.call("DELETE", f"/api/cameras/{self.job['camera_id']}", self.boss)[0], 200)
        self.assertFalse(folder.exists())
        self.assertFalse(evidence.exists())


class PortalRecipientTests(tc.ServerScratch):
    """A citation the automatic reviewer addressed to a driver account (no registered owner for the plate)."""

    def setUp(self):
        super().setUp()
        self.vid = self.case(plate="DHAKA METRO-GA 99-9999")
        self.row, _, _ = self.issue(self.vid, explanation="Your car crossed the solid line at 10:37.",
                                    recipient_user_id=self.driver)
        self.no = self.row["citation_no"]

    def test_the_driver_sees_it_with_the_explanation(self):
        status, body = self.get_json("/api/portal/violations", self.drv)
        self.assertEqual(status, 200)
        item = next(i for i in body["items"] if i["id"] == self.vid)
        self.assertEqual(item["citation"]["number"], self.no)
        self.assertEqual(item["citation"]["explanation"], "Your car crossed the solid line at 10:37.")
        self.assertTrue(item["snapshot"] and item["snapshot"].startswith("/m/"))
        status, one = self.get_json(f"/api/portal/violation/{self.vid}", self.drv)
        self.assertEqual((status, one["citation"]["explanation"][:9]), (200, "Your car "))

    def test_nobody_else_does(self):
        other = self.sign_in(self.store.add_user("driver", "Other", licence_no="DK7654321", phone="+8801700000000"), "driver")
        _, body = self.get_json("/api/portal/violations", other)
        self.assertNotIn(self.vid, [i["id"] for i in body["items"]])
        self.assertEqual(self.call("GET", f"/api/portal/violation/{self.vid}", other)[0], 404)
        self.assertEqual(self.call("GET", f"/api/portal/citations/{self.no}/dispute", other)[0], 404)

    def test_the_driver_can_look_into_disputing_it(self):
        status, body = self.get_json(f"/api/portal/citations/{self.no}/dispute", self.drv)
        self.assertEqual((status, body["can_dispute"]), (200, True))

    def test_the_reviewers_notes_to_the_police_are_not_shown(self):
        self.store.set_vlm(self.vid, "done", {"verdict": "violation", "police_note": "internal note", "error": "",
                                              "tokens": 5, "route_reason": "why", "driver_explanation": "ok"})
        _, body = self.get_json("/api/portal/violations", self.drv)
        item = next(i for i in body["items"] if i["id"] == self.vid)
        self.assertEqual(item["vlm"], {"verdict": "violation", "driver_explanation": "ok"})
        self.assertNotIn("internal note", json.dumps(body))

    def test_staff_lists_carry_the_explanation_too(self):
        _, body = self.get_json(f"/api/violations/{self.vid}", self.ctrl)
        self.assertEqual(body["citation_explanation"], "Your car crossed the solid line at 10:37.")

    def test_the_recipient_is_emailed_unless_the_plate_has_a_registered_owner(self):
        self.store.update_user(self.driver, email="driver@example.com")
        self.srv.registry_mod.ensure_schema(self.store)             # the owner registry is the payments module's table
        queued = []
        with mock.patch.object(self.srv.pay.mailer, "enqueue", lambda *a, **k: queued.append((a, k))):
            self.srv.notify_recipient(self.store.citation(self.no), self.store.violation(self.vid))
        (args, kw), = queued
        self.assertEqual((args[0], args[1], kw["related"]), ("citation_issued", "driver@example.com", self.no))
        self.assertIn("Your car crossed the solid line", args[3])
        queued.clear()
        with mock.patch.object(self.srv.pay.mailer, "enqueue", lambda *a, **k: queued.append(a)), \
                mock.patch.object(self.srv.registry_mod, "by_plate", lambda store, plate: {"email": "owner@example.com"}):
            self.srv.notify_recipient(self.store.citation(self.no), self.store.violation(self.vid))
        self.assertEqual(queued, [])


if __name__ == "__main__":
    unittest.main()
