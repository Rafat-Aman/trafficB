"""Runpod Serverless worker (serverless/handler.py, run_pipeline.py, start.sh, bundle_manifest.txt).

    .venv/bin/python -m unittest tests.test_serverless_worker -v

No detector and no GPU: the handler runs end to end against a local HTTP server that plays the site (bundle, video with
Range support, results PUT), and the bundle's run_pipeline.py is a small stub that loads the REAL run_pipeline module with
its stage runner and decoder check replaced by fakes. The probe tests use tiny clips made here with ffmpeg (320x240, a few
seconds) and skip cleanly where this ffmpeg cannot make one. The runpod package is not needed.
"""
import ast
import collections
import contextlib
import glob
import hashlib
import http.server
import importlib.util
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SERVERLESS = ROOT / "serverless"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


handler = load("serverless_handler", SERVERLESS / "handler.py")
rp = load("serverless_run_pipeline", SERVERLESS / "run_pipeline.py")
HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


# ------------------------------------------------------------------------------------------------ tiny clips

def ffmpeg(*args):
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", *args], capture_output=True, text=True)
    return r.returncode == 0, r.stderr


def make_clip(path, seconds=4, rate=15, size="320x240", pre=(), post=(), pix="yuv420p"):
    """A synthetic H.264 clip. pre/post: extra ffmpeg options before -i / before the output. True if it was made."""
    ok, _ = ffmpeg(*pre, "-f", "lavfi", "-i", f"testsrc=size={size}:rate={rate}", "-t", str(seconds), "-an",
                   "-c:v", "libx264", "-pix_fmt", pix, *post, str(path))
    return ok and Path(path).is_file()


# ------------------------------------------------------------------------------------------------ the fake site

class Site:
    """Stands in for trafficbd.me: GET /bundle.tar, GET /video (Range), GET /expired (403), PUT /results."""

    def __init__(self, bundle, video):
        self.bundle, self.video = bundle, video
        self.hits = collections.Counter()
        self.seen_paths = []
        self.put_body = None
        self.fail_puts = 0                  # answer this many PUTs with HTTP 500 first
        self.cut_video_once = False         # first video response stops halfway (the client must resume)
        self.drive_status, self.drive_body = 200, b""      # what GET /drivepage answers (a stand-in for Drive's page)
        site = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                site.seen_paths.append(self.path)
                path = self.path.split("?")[0]
                if path == "/expired":
                    return self.send_error(403)
                if path == "/drivepage":
                    self.send_response(site.drive_status)
                    self.send_header("Content-Length", str(len(site.drive_body)))
                    self.end_headers()
                    return self.wfile.write(site.drive_body)
                data = site.bundle if path == "/bundle.tar" else site.video if path == "/video" else None
                if data is None:
                    return self.send_error(404)
                site.hits["bundle" if path == "/bundle.tar" else "video"] += 1
                start = 0
                m = re.match(r"bytes=(\d+)-", self.headers.get("Range", ""))
                if m:
                    start = int(m.group(1))
                    if start >= len(data):
                        return self.send_error(416)
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                else:
                    self.send_response(200)
                body = data[start:]
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if path == "/video" and site.cut_video_once and not m:
                    site.cut_video_once = False
                    self.wfile.write(body[:len(body) // 2])
                    self.wfile.flush()
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                self.wfile.write(body)

            def do_PUT(self):
                site.seen_paths.append(self.path)
                site.hits["put"] += 1
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if site.fail_puts > 0:
                    site.fail_puts -= 1
                    return self.send_error(500)
                site.put_body = body
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def url(self, path):
        return f"{self.base}{path}?exp=1999999999&sig=SECRETSIGNATURE0123"


# The fake stage runner. It is used twice: written as the bundle's serverless/run_pipeline.py (a stub that loads the real
# module and fakes its two outside-world functions) and exec'd in-process by the run_pipeline tests.
FAKE_SRC = r'''
import json, os, sys
from pathlib import Path

def install(rp, decode_results=None):
    real_run = rp.run_cmd
    calls = []
    results = list(decode_results or [])
    def fake_run(cmd, cwd, env, on_line=None, timeout=None):
        if cmd[0] == "ffmpeg":
            return real_run(cmd, cwd, env, on_line, timeout)
        args = [str(c) for c in cmd]
        i = args.index("tools/field_test.py")
        name = args[i + 2] if args[i + 1] == "stage" else "harvest"
        out = Path(args[args.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        calls.append({"stage": name, "args": args[i + 1:], "secret_env": sorted(k for k in env if "KEY" in k or "SECRET" in k),
                      "threads": env.get("OMP_NUM_THREADS"), "cpus": env.get("FIELDTEST_CPUS"), "timeout": timeout})
        (out / "fake_cmds.json").write_text(json.dumps(calls))
        if name in os.environ.get("FAKE_FAIL", "").split(","):
            on_line(name + " blew up"); return 1
        def put(rel, data=b"x"):
            p = out / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data if isinstance(data, bytes) else data.encode())
        if name == "harvest":
            on_line("video x.mp4: 320x240 display"); on_line("[harvest] 30/60 frames (50%) at f=29 | decode 40.0 fps")
            on_line("harvest done: 60 frames in 3s (20.0 fps), consumers none, disabled none")
            put("meta.json", json.dumps({"decoder": "cuda", "n_processed": 60})); put("tracks.jsonl", '{"f":0}\n')
            put("harvest_errors.json", "{}")
        else:
            on_line("stage " + name + ": done"); put("stage_" + name + ".json", "{}")
        files = {"rules": ["rules/events.json", "rules/wrongway_view0.jpg", "rules/crossings.json"],
                 "render": ["render/events/V4_1_f10.jpg", "render/events/V4_1_f10.mp4", "render/annotated.mp4", "render/index.json"],
                 "plates": ["plates/plates.json", "plates/best/1_final.png", "plates/samples/1.png", "plates/sheets/1.jpg"],
                 "report": ["report/index.html"], "roadmarks": ["roadmarks/roadmarks.json"], "roadrules": ["roadrules/roadrules.json"],
                 "background": ["background/views.json", "background/samples/1.png"], "helmet": ["helmet/events.json", "helmet/crops/1.jpg"],
                 "indicators": ["indicators/summary.json", "indicators/part_0.npz"]}
        for rel in files.get(name, []):
            put(rel, "{}" if rel.endswith(".json") else b"x")
        if name == "background":
            put("turns/movements.json", "{}")
        return 0
    def fake_decode(repo, video, **kw):
        if results:
            return results.pop(0)
        return {"ok": True, "kind": "decode", "decoder": "cuda", "decode_fps": 31.5, "decoder_log": [], "seek_exact": True}
    rp.run_cmd = fake_run
    rp.decode_check = fake_decode
    rp.gpu_info = lambda: "FAKE GPU, 1 MiB"
    rp.library_versions = lambda: {"torch": "fake"}
    return calls
'''

STUB = ("import sys\nsys.path.insert(0, %r)\nimport run_pipeline as rp\n" % str(SERVERLESS)
        + FAKE_SRC + "\ninstall(rp)\nsys.exit(rp.main())\n")


def fake_ns():
    ns = {}
    exec(compile(FAKE_SRC, "fake_runner", "exec"), ns)
    return ns


def make_bundle():
    """An uncompressed tar with every file the handler requires (tiny dummies) and the stub run_pipeline.py."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name in list(handler.REQUIRED_FILES) + [handler.HELMET_FILE]:
            data = STUB.encode() if name == "serverless/run_pipeline.py" else b"dummy " + name.encode()
            ti = tarfile.TarInfo(name)
            ti.size, ti.mtime = len(data), 0
            tar.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


# ------------------------------------------------------------------------------------------------ masking

class MaskTests(unittest.TestCase):
    def test_query_string_hidden_path_kept(self):
        s = handler.mask("GET https://trafficbd.me/api/gpu/jobs/abc/video?exp=1763700000&sig=deadbeef0123 failed")
        self.assertNotIn("deadbeef", s)
        self.assertNotIn("1763700000", s)
        self.assertIn("https://trafficbd.me/api/gpu/jobs/abc/video?<hidden>", s)

    def test_bare_parameters_hidden(self):
        self.assertNotIn("abc123", handler.mask("retry with sig=abc123 and token=zzz"))

    def test_plain_text_untouched(self):
        self.assertEqual(handler.mask("harvest 42%"), "harvest 42%")

    def test_short_masks_and_truncates(self):
        s = handler.short("x " * 400 + "https://a.b/c?sig=SECRET")
        self.assertLessEqual(len(s), 300)
        self.assertNotIn("SECRET", s)


class ProgressTests(unittest.TestCase):
    def test_throttle_keeps_stage_changes_and_completion(self):
        sent = []
        p = handler.Progress(sent.append, interval=3600)
        for t in ("harvest 1%", "harvest 2%", "harvest 3%", "plates 0%", "plates 50%", "plates 100%"):
            p(t)
        self.assertEqual(sent, ["harvest 1%", "plates 0%", "plates 100%"])

    def test_failing_sender_does_not_raise(self):
        def boom(text):
            raise RuntimeError("down")
        with contextlib.redirect_stdout(io.StringIO()):
            handler.Progress(boom)("harvest 1%")


# ------------------------------------------------------------------------------------------------ input

class ValidateTests(unittest.TestCase):
    GOOD = {"job_id": "abc123", "bundle": {"url": "https://x/b?sig=1", "sha256": "a" * 64},
            "video": {"url": "https://x/v?sig=1", "name": "my clip (1).MOV", "bytes": 10},
            "results_url": "https://x/r?sig=1", "opts": {"rules": ["V4", "V5"], "helmet": False}}

    def bad(self, **changes):
        inp = json.loads(json.dumps(self.GOOD))
        inp.update(changes)
        with self.assertRaises(handler.JobError) as cm:
            handler.validate_input(inp)
        return str(cm.exception)

    def test_good_input_normalised(self):
        job = handler.validate_input(self.GOOD)
        self.assertEqual(job["video_name"], "my_clip__1_.MOV")
        self.assertEqual(job["opts"], {"rules": ["V4", "V5"], "helmet": False, "trim": None})

    def test_problems_named(self):
        self.assertIn("job_id", self.bad(job_id="../x"))
        self.assertIn("sha256", self.bad(bundle={"url": "https://x", "sha256": "zz"}))
        self.assertIn("video.url", self.bad(video={"url": "ftp://x"}))
        self.assertIn("results_url", self.bad(results_url=""))
        self.assertIn("rules", self.bad(opts={"rules": ["rm -rf"]}))
        with self.assertRaises(handler.JobError):
            handler.validate_input("not a dict")

    def test_odd_video_name_gets_an_extension(self):
        inp = json.loads(json.dumps(self.GOOD))
        inp["video"]["name"] = "../../etc/passwd"
        self.assertEqual(handler.validate_input(inp)["video_name"], "passwd.mp4")


# ------------------------------------------------------------------------------------------------ results tar

class ResultsTarTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.run_dir = self.tmp / "run"

    def put(self, rel, data=b"x"):
        p = self.run_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return p

    def names(self):
        return {rel for _, rel in handler.results_files(self.run_dir)[0]}

    def test_layout_and_exclusions(self):
        for rel in ("meta.json", "stage_rules.json", "tracks.jsonl", "worker.json", "rules/events.json",
                    "rules/wrongway_view0.jpg", "render/events/V4_1_f10.jpg", "render/events/V4_1_f10.mp4",
                    "plates/plates.json", "plates/best/1_final.png", "report/index.html", "roadmarks/a.json",
                    "roadrules/a.json", "turns/movements.json", "indicators/summary.json", "background/views.json"):
            self.put(rel)
        for rel in ("helmet/crops/1.jpg", "plates/samples/1.png", "plates/sheets/1.jpg", "background/samples/1.png",
                    "indicators/part_0.npz", "indicators/part_12.npz", "render/annotated.mp4", "x.part"):
            self.put(rel)
        names = self.names()
        for keep in ("meta.json", "tracks.jsonl", "rules/events.json", "render/events/V4_1_f10.mp4",
                     "plates/best/1_final.png", "report/index.html", "worker.json", "indicators/summary.json"):
            self.assertIn(keep, names)
        for gone in ("helmet/crops/1.jpg", "plates/samples/1.png", "plates/sheets/1.jpg", "background/samples/1.png",
                     "indicators/part_0.npz", "indicators/part_12.npz", "render/annotated.mp4", "x.part"):
            self.assertNotIn(gone, names)

    def test_tar_has_run_prefix_and_matching_hash(self):
        self.put("meta.json", b'{"a": 1}')
        self.put("rules/events.json", b"[]")
        size, sha, notes = handler.build_results_tar(self.run_dir, self.tmp / "r.tar")
        self.assertEqual(size, (self.tmp / "r.tar").stat().st_size)
        self.assertEqual(sha, hashlib.sha256((self.tmp / "r.tar").read_bytes()).hexdigest())
        with tarfile.open(self.tmp / "r.tar") as tar:          # plain tar: readable with the strict "r:" mode too
            names = tar.getnames()
            self.assertEqual(tar.extractfile("run/meta.json").read(), b'{"a": 1}')
        self.assertTrue(all(n == "run" or n.startswith("run/") for n in names))
        self.assertIn("run/rules/events.json", names)

    def test_big_tracks_left_out(self):
        self.put("tracks.jsonl", b"x" * 100)
        with mock.patch.object(handler, "MAX_TRACKS_BYTES", 50):
            files, notes = handler.results_files(self.run_dir)
        self.assertEqual(files, [])
        self.assertTrue(any("tracks.jsonl" in n for n in notes))

    def test_symlinks_skipped(self):
        self.put("meta.json")
        (self.run_dir / "evil").symlink_to("/etc/passwd")
        (self.run_dir / "evildir").symlink_to("/etc")
        self.assertEqual(self.names(), {"meta.json"})

    def test_oversize_drops_largest_clips_first(self):
        self.put("meta.json", b"m")
        self.put("render/events/A.mp4", b"x" * 500)
        self.put("render/events/B.mp4", b"x" * 100)
        self.put("render/events/A.jpg", b"x" * 50)
        with mock.patch.object(handler, "MAX_RESULTS_BYTES", 300):
            files, notes = handler.results_files(self.run_dir)
        names = {rel for _, rel in files}
        self.assertNotIn("render/events/A.mp4", names)
        self.assertIn("render/events/B.mp4", names)
        self.assertIn("render/events/A.jpg", names)
        self.assertTrue(notes)


class BundleSafetyTests(unittest.TestCase):
    def tar_with(self, name, kind=tarfile.REGTYPE, link=""):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            ti = tarfile.TarInfo(name)
            ti.type, ti.linkname = kind, link
            ti.size = 1 if kind == tarfile.REGTYPE else 0
            tar.addfile(ti, io.BytesIO(b"x") if kind == tarfile.REGTYPE else None)
        buf.seek(0)
        return tarfile.open(fileobj=buf)

    def test_rejects_traversal_absolute_and_links(self):
        for name, kind in (("../evil", tarfile.REGTYPE), ("/abs/evil", tarfile.REGTYPE), ("a/../../b", tarfile.REGTYPE),
                           ("lnk", tarfile.SYMTYPE)):
            with self.assertRaises(handler.JobError, msg=name):
                handler._safe_members(self.tar_with(name, kind, "/etc/passwd"))

    def test_accepts_plain_files(self):
        self.assertEqual(len(handler._safe_members(self.tar_with("models/a.pt"))), 1)


# ------------------------------------------------------------------------------------------------ download

class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.data = os.urandom(300_000)
        self.site = Site(b"", self.data)
        self.addCleanup(self.site.close)
        p = mock.patch.object(handler, "_sleep", lambda s: None)
        p.start()
        self.addCleanup(p.stop)

    def run_download(self, path="/video", **kw):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            try:
                return handler.download(self.site.url(path), self.tmp / "v.bin", "video", **kw), out.getvalue()
            except handler.JobError as e:
                return e, out.getvalue()

    def test_plain_download(self):
        n, _ = self.run_download(expected_bytes=len(self.data))
        self.assertEqual(n, len(self.data))
        self.assertEqual((self.tmp / "v.bin").read_bytes(), self.data)

    def test_resumes_with_range_after_a_cut(self):
        self.site.cut_video_once = True
        n, out = self.run_download(expected_bytes=len(self.data))
        self.assertEqual(n, len(self.data))
        self.assertEqual((self.tmp / "v.bin").read_bytes(), self.data)
        self.assertEqual(self.site.hits["video"], 2)             # the second request carried a Range header
        self.assertNotIn("SECRETSIGNATURE", out)

    def test_continues_an_old_partial_file(self):
        (self.tmp / "v.bin.part").write_bytes(self.data[:1000])
        n, _ = self.run_download(expected_bytes=len(self.data))
        self.assertEqual((self.tmp / "v.bin").read_bytes(), self.data)

    def test_expired_link_fails_fast_without_the_url(self):
        err, out = self.run_download("/expired")
        self.assertIsInstance(err, handler.JobError)
        self.assertIn("HTTP 403", str(err))
        self.assertNotIn("SECRETSIGNATURE", str(err) + out)
        self.assertEqual(self.site.hits["video"], 0)

    def test_wrong_size_is_an_error(self):
        err, _ = self.run_download(expected_bytes=len(self.data) + 5)
        self.assertIsInstance(err, handler.JobError)


# ------------------------------------------------------------------------------------------------ the whole handler

class HandlerEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not HAVE_FFMPEG:
            raise unittest.SkipTest("ffmpeg/ffprobe not installed")
        cls.tmp = Path(tempfile.mkdtemp())
        cls.clip = cls.tmp / "clip.mp4"
        if not make_clip(cls.clip, seconds=4):
            raise unittest.SkipTest("this ffmpeg cannot make a test clip")
        cls.short = cls.tmp / "short.mp4"
        make_clip(cls.short, seconds=1)
        cls.long = cls.tmp / "long.mp4"                  # a keyframe every second so a stream-copy cut lands near its start
        make_clip(cls.long, seconds=12, post=("-g", "15"))
        cls.bundle = make_bundle()
        cls.sha = hashlib.sha256(cls.bundle).hexdigest()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.home = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.home, ignore_errors=True)
        env = mock.patch.dict(os.environ, {"WORKER_HOME": str(self.home), "DASHSCOPE_API_KEY": "key-should-not-leak",
                                           "RUNPOD_AI_API_KEY": "rp-should-not-leak"})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("FAKE_FAIL", None)
        slp = mock.patch.object(handler, "_sleep", lambda s: None)
        slp.start()
        self.addCleanup(slp.stop)
        self.site = Site(self.bundle, self.clip.read_bytes())
        self.addCleanup(self.site.close)

    def job(self, **changes):
        inp = {"job_id": "job1", "bundle": {"url": self.site.url("/bundle.tar"), "sha256": self.sha},
               "video": {"url": self.site.url("/video"), "name": "20261106_103754.mp4", "bytes": self.clip.stat().st_size},
               "results_url": self.site.url("/results"), "opts": {"rules": ["V4", "V5", "V12", "V13"], "helmet": False}}
        inp.update(changes)
        return inp

    def run_job(self, inp=None):
        msgs, out = [], io.StringIO()
        with contextlib.redirect_stdout(out):
            result = handler.process_job(inp or self.job(), progress=msgs.append)
        return result, msgs, out.getvalue()

    def uploaded(self):
        self.assertIsNotNone(self.site.put_body, "nothing was uploaded")
        tar = tarfile.open(fileobj=io.BytesIO(self.site.put_body))
        return tar, set(tar.getnames())

    def test_success_path(self):
        res, msgs, log = self.run_job()
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["results_bytes"], len(self.site.put_body))
        self.assertEqual(res["results_sha256"], hashlib.sha256(self.site.put_body).hexdigest())
        tar, names = self.uploaded()
        for want in ("run/meta.json", "run/tracks.jsonl", "run/stage_rules.json", "run/rules/events.json",
                     "run/render/events/V4_1_f10.mp4", "run/plates/plates.json", "run/plates/best/1_final.png",
                     "run/report/index.html", "run/roadmarks/roadmarks.json", "run/roadrules/roadrules.json",
                     "run/turns/movements.json", "run/worker.json", "run/worker.log"):
            self.assertIn(want, names)
        for gone in ("run/render/annotated.mp4", "run/helmet/crops/1.jpg", "run/plates/samples/1.png",
                     "run/background/samples/1.png", "run/indicators/part_0.npz"):
            self.assertNotIn(gone, names)
        # worker.json inside the tar is the same dict as the returned one
        self.assertEqual(json.loads(tar.extractfile("run/worker.json").read()), json.loads(json.dumps(res["worker"])))
        w = res["worker"]
        self.assertEqual((w["decoder"], w["decode_fps"], w["imgsz"]), ("cuda", 31.5, 1280))
        self.assertEqual((w["input"]["w"], w["input"]["h"], w["input"]["codec"]), (320, 240, "h264"))
        self.assertEqual(w["stages"]["harvest"]["exit"], 0)
        self.assertEqual(w["stages"]["report"]["exit"], 0)
        self.assertEqual(w["harvest_fps"], 20.0)
        self.assertEqual(w["gpu"], "FAKE GPU, 1 MiB")
        self.assertEqual(set(w["timings"]), {"bundle_s", "video_s", "pipeline_s"})

    def test_commands_follow_the_pod_script(self):
        res, msgs, log = self.run_job()
        tar, _ = self.uploaded()
        calls = json.loads(tar.extractfile("run/fake_cmds.json").read())
        self.assertEqual([c["stage"] for c in calls], ["harvest", "background", "roadmarks", "roadrules", "plates", "indicators",
                                                       "rules", "render", "report"])
        harvest = calls[0]["args"]
        self.assertEqual(harvest[harvest.index("--imgsz") + 1], "1280")
        self.assertEqual(harvest[harvest.index("--step") + 1], "1")
        by = {c["stage"]: c["args"] for c in calls}
        self.assertIn("vlm=off", by["roadrules"])
        self.assertNotIn("vlm=off", by["plates"])
        self.assertIn("only=events", by["render"])
        for stage in ("background", "plates", "rules", "report"):
            self.assertIn("ocr=surveillance.fieldtest.ocr_v4:PlateOCRv4", by[stage])
            self.assertTrue(any(a.startswith("video=") for a in by[stage]))
        for c in calls:
            self.assertEqual(c["secret_env"], [], "a key reached a pipeline process")

    def test_helmet_stage_only_when_asked(self):
        inp = self.job(opts={"rules": ["V6"], "helmet": True})
        self.run_job(inp)
        tar, _ = self.uploaded()
        stages = [c["stage"] for c in json.loads(tar.extractfile("run/fake_cmds.json").read())]
        self.assertEqual(stages.index("helmet"), stages.index("rules") - 1)

    def test_progress_and_no_leaks(self):
        res, msgs, log = self.run_job()
        for want in ("bundle 100%", "video 100%", "harvest 50%", "harvest 100%", "plates 0%", "upload 100%"):
            self.assertIn(want, msgs)
        everything = log + "\n".join(msgs) + json.dumps(res) + self.site.put_body.decode("latin-1")
        self.assertNotIn("SECRETSIGNATURE", everything)
        self.assertNotIn("sig=", log)
        self.assertNotIn("should-not-leak", everything)

    def test_job_folder_deleted_and_bundle_cached(self):
        self.run_job()
        self.assertEqual(list(handler.jobs_dir().iterdir()), [])
        self.assertTrue((handler.cache_dir() / f"bundle-{self.sha}" / ".ok").is_file())
        self.assertEqual(self.site.hits["bundle"], 1)
        self.run_job(self.job(job_id="job2"))
        self.assertEqual(self.site.hits["bundle"], 1, "the bundle was fetched again")
        self.assertEqual(self.site.hits["video"], 2)

    def test_handled_failures_never_use_the_error_key(self):
        os.environ["FAKE_FAIL"] = "rules"
        for res in (self.run_job()[0], self.run_job({"job_id": "x"})[0],
                    self.run_job(self.job(bundle={"url": self.site.url("/bundle.tar"), "sha256": "0" * 64}))[0]):
            self.assertFalse(res["ok"])
            self.assertNotIn("error", res)              # Runpod would drop the rest of the output
            self.assertIsInstance(res["failure"], str)
            self.assertIn("worker", res)

    def test_a_bug_in_the_handler_is_raised_with_a_masked_message(self):
        boom = ValueError("boom while fetching https://x.example/y?exp=1&sig=SECRETSIGNATURE0123")
        with mock.patch.object(handler, "ensure_bundle", side_effect=boom), contextlib.redirect_stdout(io.StringIO()) as log:
            with self.assertRaises(RuntimeError) as cm:
                handler.process_job(self.job())
        self.assertIn("worker crashed", str(cm.exception))
        self.assertNotIn("SECRETSIGNATURE", str(cm.exception) + log.getvalue())
        self.assertEqual(list(handler.jobs_dir().iterdir()), [])        # the job folder is still cleaned

    def test_time_budget_reaches_the_pipeline_minus_what_the_downloads_took(self):
        inp = self.job(opts={"rules": ["V4"], "helmet": False, "time_budget_s": 7080})
        res, _, _ = self.run_job(inp)
        self.assertTrue(res["ok"], res)
        self.assertTrue(7000 < res["worker"]["time_budget_s"] <= 7080, res["worker"]["time_budget_s"])
        tar, _ = self.uploaded()
        calls = json.loads(tar.extractfile("run/fake_cmds.json").read())
        self.assertTrue(all(0 < c["timeout"] < 7080 for c in calls))     # every child has a kill time

    def test_bad_time_budget_is_refused(self):
        res, _, _ = self.run_job(self.job(opts={"time_budget_s": -5}))
        self.assertFalse(res["ok"])
        self.assertIn("time_budget_s", res["failure"])

    def test_wrong_bundle_hash_is_refused(self):
        res, _, _ = self.run_job(self.job(bundle={"url": self.site.url("/bundle.tar"), "sha256": "0" * 64}))
        self.assertFalse(res["ok"])
        self.assertIn("checksum", res["failure"])
        self.assertIsNone(self.site.put_body)

    def test_expired_video_link(self):
        res, _, log = self.run_job(self.job(video={"url": self.site.url("/expired"), "name": "a.mp4", "bytes": 5}))
        self.assertFalse(res["ok"])
        self.assertIn("HTTP 403", res["failure"])
        self.assertNotIn("SECRETSIGNATURE", res["failure"] + log)

    def test_bad_input_is_a_short_error(self):
        res, _, _ = self.run_job({"job_id": "x"})
        self.assertFalse(res["ok"])
        self.assertLess(len(res["failure"]), 120)
        self.assertEqual(self.site.hits, collections.Counter())

    def test_results_upload_is_retried(self):
        self.site.fail_puts = 2
        res, _, _ = self.run_job()
        self.assertTrue(res["ok"], res)
        self.assertEqual(self.site.hits["put"], 3)

    def test_upload_that_never_works_fails_the_job(self):
        self.site.fail_puts = 99
        res, _, _ = self.run_job()
        self.assertFalse(res["ok"])
        self.assertIn("upload failed", res["failure"])

    def test_failed_stage_is_recorded_and_the_rest_continue(self):
        os.environ["FAKE_FAIL"] = "plates"
        res, _, _ = self.run_job()
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["worker"]["stages"]["plates"]["exit"], 1)
        self.assertEqual(res["worker"]["stages"]["rules"]["exit"], 0)
        self.assertTrue(any("plates" in w for w in res["worker"]["warnings"]))

    def test_failed_rules_stage_fails_the_job_but_partial_results_go_up(self):
        os.environ["FAKE_FAIL"] = "rules"
        res, _, _ = self.run_job()
        self.assertFalse(res["ok"])
        self.assertIn("rules stage failed", res["failure"])
        self.assertIn("worker", res)
        _, names = self.uploaded()
        self.assertIn("run/stage_plates.json", names)
        self.assertIn("run/worker.json", names)

    def test_failed_harvest_builds_only_the_report(self):
        os.environ["FAKE_FAIL"] = "harvest"
        res, _, _ = self.run_job()
        self.assertFalse(res["ok"])
        self.assertIn("harvest failed", res["failure"])
        tar, names = self.uploaded()
        stages = [c["stage"] for c in json.loads(tar.extractfile("run/fake_cmds.json").read())]
        self.assertEqual(stages, ["harvest", "report"])

    def test_unusable_video_fails_before_the_pipeline_and_uploads_nothing(self):
        self.site.video = self.short.read_bytes()
        res, _, _ = self.run_job(self.job(video={"url": self.site.url("/video"), "name": "s.mp4", "bytes": len(self.site.video)}))
        self.assertFalse(res["ok"])
        self.assertIn("only 1.0 s long", res["failure"])
        self.assertIsNone(self.site.put_body)

    def test_missing_model_in_bundle(self):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for name in ("tools/field_test.py", "serverless/run_pipeline.py"):
                ti = tarfile.TarInfo(name)
                ti.size = 1
                tar.addfile(ti, io.BytesIO(b"x"))
        self.site.bundle = buf.getvalue()
        res, _, _ = self.run_job(self.job(bundle={"url": self.site.url("/bundle.tar"),
                                                  "sha256": hashlib.sha256(self.site.bundle).hexdigest()}))
        self.assertFalse(res["ok"])
        self.assertIn("bd_vehicles_best.pt", res["failure"])

    # ---- Google Drive form of `video`, and trim
    def drive_job(self, **opts):
        return self.job(video={"drive_id": "D" * 28, "name": "x.mp4"},
                        opts={"rules": ["V4"], "helmet": False, **opts})

    def fake_drive(self, source, name="Drive Clip.MOV"):
        calls = []

        def fetch(drive_id, out_dir):
            calls.append(drive_id)
            p = Path(out_dir) / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(Path(source).read_bytes())
            return str(p)

        patch = mock.patch.object(handler, "_gdown_fetch", fetch)
        patch.start()
        self.addCleanup(patch.stop)
        return calls

    def video_arg(self, tar):
        calls = json.loads(tar.extractfile("run/fake_cmds.json").read())
        return calls[0]["args"][calls[0]["args"].index("--video") + 1]

    def test_drive_video_is_fetched_by_the_worker_not_the_site(self):
        calls = self.fake_drive(self.clip)
        res, msgs, log = self.run_job(self.drive_job())
        self.assertTrue(res["ok"], res)
        self.assertEqual(calls, ["D" * 28])
        self.assertEqual(self.site.hits["video"], 0)
        w = res["worker"]
        self.assertEqual(w["video_source"], "drive")
        self.assertEqual(w["drive_file"], {"name": "Drive Clip.MOV", "bytes": self.clip.stat().st_size})
        tar, _ = self.uploaded()
        self.assertTrue(self.video_arg(tar).endswith("Drive_Clip.MOV"))
        self.assertIn("video 100%", msgs)
        self.assertNotIn("D" * 28, log)                           # the file id is not printed in full

    def test_drive_quota_is_a_handled_failure_without_retries(self):
        n = []
        def fetch(drive_id, out_dir):
            n.append(1)
            raise RuntimeError("Too many users have viewed or downloaded this file recently. Please try accessing the file again later")
        with mock.patch.object(handler, "_gdown_fetch", fetch):
            res, _, _ = self.run_job(self.drive_job())
        self.assertFalse(res["ok"])
        self.assertEqual(res["failure"], handler.DRIVE_QUOTA_MSG)
        self.assertIn("too many downloads today", res["failure"])
        self.assertEqual(len(n), 1)
        self.assertNotIn("error", res)

    def test_drive_private_file(self):
        def fetch(drive_id, out_dir):
            raise RuntimeError("Failed to retrieve file url: Cannot retrieve the public link of the file. You may need to change "
                               "the permission to 'Anyone with the link'.")
        self.site.drive_status, self.site.drive_body = 404, b"Sorry, the file you have requested does not exist."
        with mock.patch.object(handler, "_gdown_fetch", fetch), mock.patch.object(handler, "DRIVE_URL", self.site.base + "/drivepage?id={}"):
            res, _, _ = self.run_job(self.drive_job())
        self.assertFalse(res["ok"])
        self.assertEqual(res["failure"], handler.DRIVE_PRIVATE_MSG)
        self.assertIn("Anyone with the link", res["failure"])

    def test_gdowns_generic_message_is_sorted_out_by_asking_drive(self):
        generic = ("Cannot retrieve the public link of the file. You may need to change the permission to 'Anyone with the "
                   "link', or have had many accesses.")
        def fetch(drive_id, out_dir):
            raise RuntimeError(generic)
        url = mock.patch.object(handler, "DRIVE_URL", self.site.base + "/drivepage?id={}")
        url.start()
        self.addCleanup(url.stop)
        self.site.drive_status, self.site.drive_body = 403, b"<p>Sorry, you can't view or download this file at this time. " \
            b"Too many users have viewed or downloaded this file recently.</p>"
        with mock.patch.object(handler, "_gdown_fetch", fetch):
            self.assertEqual(self.run_job(self.drive_job())[0]["failure"], handler.DRIVE_QUOTA_MSG)
        self.site.drive_status, self.site.drive_body = 200, b"<html>nothing helpful</html>"        # Drive does not say either
        with mock.patch.object(handler, "_gdown_fetch", fetch):
            self.assertEqual(self.run_job(self.drive_job())[0]["failure"], handler.DRIVE_UNSURE_MSG)

    def test_drive_transient_errors_are_retried_up_to_three_times(self):
        pauses, seen = [], []
        def fetch(drive_id, out_dir):
            seen.append(1)
            if len(seen) < 3:
                raise ConnectionError("connection reset")
            p = Path(out_dir) / "ok.mp4"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(self.clip.read_bytes())
            return str(p)
        with mock.patch.object(handler, "_gdown_fetch", fetch), mock.patch.object(handler, "_drive_probe", lambda i: ""), \
                mock.patch.object(handler, "_sleep", pauses.append):
            res, _, _ = self.run_job(self.drive_job())
        self.assertTrue(res["ok"], res)
        self.assertEqual(len(seen), 3)
        self.assertEqual(pauses, [10, 20])                          # backoff between the tries

    def test_drive_gives_up_after_three_tries(self):
        seen = []
        def fetch(drive_id, out_dir):
            seen.append(1)
            return None                                             # gdown sometimes only prints and returns nothing
        with mock.patch.object(handler, "_gdown_fetch", fetch), mock.patch.object(handler, "_drive_probe", lambda i: ""):
            res, _, _ = self.run_job(self.drive_job())
        self.assertFalse(res["ok"])
        self.assertEqual(len(seen), 3)
        self.assertIn("failed after 3 tries", res["failure"])

    def test_missing_gdown_is_a_handled_failure(self):
        with mock.patch.dict(sys.modules, {"gdown": None}):
            res, _, _ = self.run_job(self.drive_job())
        self.assertFalse(res["ok"])
        self.assertIn("no gdown", res["failure"])

    def test_video_needs_exactly_one_source(self):
        for video in ({"url": self.site.url("/video"), "drive_id": "D" * 28}, {"drive_id": "short"}, {"drive_id": 5}, {}):
            res, _, _ = self.run_job(self.job(video=video))
            self.assertFalse(res["ok"], video)

    def test_trim_cuts_the_slice_and_frees_the_full_download(self):
        self.site.video = self.long.read_bytes()
        inp = self.job(video={"url": self.site.url("/video"), "name": "long.mp4", "bytes": len(self.site.video)},
                       opts={"rules": ["V4"], "helmet": False, "trim": {"start_s": 2, "duration_s": 5}})
        res, msgs, _ = self.run_job(inp)
        self.assertTrue(res["ok"], res)
        w = res["worker"]
        self.assertEqual((w["trim"]["start_s"], w["trim"]["duration_s"]), (2.0, 5.0))
        self.assertAlmostEqual(w["trim"]["source_duration_s"], 12.0, delta=0.5)
        self.assertLess(w["trim"]["slice_bytes"], len(self.site.video))
        self.assertIn(w["input"]["duration"], [x / 100 for x in range(350, 760)])     # the pipeline analysed the slice
        self.assertIn("trim_s", w["timings"])
        tar, _ = self.uploaded()
        self.assertTrue(self.video_arg(tar).endswith("slice.mp4"))
        self.assertIn("trim 100%", msgs)
        self.assertEqual(list(handler.jobs_dir().iterdir()), [])

    def test_trim_works_on_a_drive_video_too(self):
        self.fake_drive(self.long, "Long One.mp4")
        res, _, _ = self.run_job(self.drive_job(trim={"start_s": 0, "duration_s": 6}))
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["worker"]["video_source"], "drive")
        self.assertEqual(res["worker"]["trim"]["duration_s"], 6.0)

    def test_trim_start_past_the_end_is_a_handled_failure(self):
        self.site.video = self.long.read_bytes()
        inp = self.job(video={"url": self.site.url("/video"), "name": "long.mp4", "bytes": len(self.site.video)},
                       opts={"trim": {"start_s": 60, "duration_s": 10}})
        res, _, _ = self.run_job(inp)
        self.assertFalse(res["ok"])
        self.assertIn("starts at 60 s but the video is only 12 s long", res["failure"])
        self.assertNotIn("error", res)
        self.assertIsNone(self.site.put_body)

    def test_trim_running_past_the_end_is_cut_there_with_a_warning(self):
        self.site.video = self.long.read_bytes()
        inp = self.job(video={"url": self.site.url("/video"), "name": "long.mp4", "bytes": len(self.site.video)},
                       opts={"trim": {"start_s": 6, "duration_s": 60}})
        res, _, _ = self.run_job(inp)
        self.assertTrue(res["ok"], res)
        self.assertTrue(res["worker"]["trim"]["cut_at_end"])
        self.assertTrue(any("past the end" in x for x in res["worker"]["warnings"]))

    def test_bad_trim_numbers_are_refused(self):
        for trim in ({"start_s": -1, "duration_s": 10}, {"start_s": 0, "duration_s": 4.9}, {"start_s": 0, "duration_s": 3601},
                     {"start_s": "a", "duration_s": 10}, {"start_s": 0}, {"start_s": float("nan"), "duration_s": 10},
                     {"start_s": 0, "duration_s": True}, [1, 2]):
            res, _, _ = self.run_job(self.job(opts={"trim": trim}))
            self.assertFalse(res["ok"], trim)
            self.assertIn("trim", res["failure"])
        self.assertEqual(self.site.hits, collections.Counter())      # refused before any download

    def test_trim_bounds_are_accepted(self):
        for trim in ({"start_s": 0, "duration_s": 5}, {"duration_s": 3600}, {"start_s": 1.5, "duration_s": 30}):
            job = handler.validate_input(json.loads(json.dumps(ValidateTests.GOOD | {"opts": {"trim": trim}})))
            self.assertEqual(job["opts"]["trim"]["duration_s"], float(trim["duration_s"]))

    def test_handler_wrapper_without_runpod(self):
        self.assertIsNone(handler.runpod, "this test assumes the runpod package is not installed")
        with contextlib.redirect_stdout(io.StringIO()):
            res = handler.handler({"id": "r1", "input": {"job_id": "x"}})
        self.assertFalse(res["ok"])


# ------------------------------------------------------------------------------------------------ trim (stream copy)

@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg/ffprobe not installed")
class TrimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.src = cls.tmp / "src.mp4"
        ok, _ = ffmpeg("-f", "lavfi", "-i", "testsrc=size=320x240:rate=15", "-f", "lavfi", "-i", "sine=duration=12", "-t", "12",
                       "-c:v", "libx264", "-g", "15", "-pix_fmt", "yuv420p", "-c:a", "aac", str(cls.src))
        if not ok:
            raise unittest.SkipTest("this ffmpeg cannot make a clip with audio")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def trim(self, src, start, length):
        work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, work, ignore_errors=True)
        full = work / "full.mp4"
        shutil.copyfile(src, full)
        with contextlib.redirect_stdout(io.StringIO()):
            out, rec = handler.trim_video(full, {"start_s": start, "duration_s": length}, work, lambda t: None)
        self.assertFalse(full.exists(), "the full download must be deleted")
        return out, rec

    def streams(self, path):
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
                           capture_output=True, text=True)
        return r.stdout.split()

    def test_slice_is_a_stream_copy_with_audio(self):
        out, rec = self.trim(self.src, 3, 5)
        self.assertEqual(sorted(self.streams(out)), ["audio", "video"])
        p = rp.probe_video(out)
        self.assertEqual((p["codec"], p["w"], p["h"]), ("h264", 320, 240))     # not re-encoded, same size
        self.assertTrue(4.0 <= p["duration"] <= 7.0, p["duration"])
        self.assertAlmostEqual(rec["source_duration_s"], 12.0, delta=0.5)

    def test_rotation_survives(self):
        rot = self.tmp / "rot.mp4"
        for pre, post in (((), ("-metadata:s:v:0", "rotate=90")), (("-display_rotation", "270"), ())):
            ok, _ = ffmpeg(*pre, "-i", str(self.src), "-c", "copy", *post, str(rot))
            if ok and rp.probe_video(rot)["rotation"] in (90, 270):
                break
        else:
            self.skipTest("this ffmpeg cannot write a rotation tag")
        out, _ = self.trim(rot, 2, 6)
        self.assertEqual(rp.probe_video(out)["rotation"], rp.probe_video(rot)["rotation"])

    def test_start_beyond_the_end(self):
        work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, work, ignore_errors=True)
        full = work / "full.mp4"
        shutil.copyfile(self.src, full)
        with self.assertRaises(handler.JobError) as cm:
            handler.trim_video(full, {"start_s": 99, "duration_s": 10}, work, lambda t: None)
        self.assertIn("only 12 s long", str(cm.exception))
        self.assertTrue(full.exists(), "nothing is deleted when the trim is refused")

    def test_unreadable_file(self):
        work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, work, ignore_errors=True)
        junk = work / "junk.mp4"
        junk.write_bytes(os.urandom(2000))
        with self.assertRaises(handler.JobError):
            handler.trim_video(junk, {"start_s": 0, "duration_s": 10}, work, lambda t: None)


# ------------------------------------------------------------------------------------------------ probe

@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg/ffprobe not installed")
class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.base = cls.tmp / "base.mp4"
        if not make_clip(cls.base, seconds=4):
            raise unittest.SkipTest("this ffmpeg cannot make a test clip")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_plain_clip(self):
        p = rp.probe_video(self.base)
        self.assertEqual((p["codec"], p["w"], p["h"], p["rotation"], p["bit_depth"]), ("h264", 320, 240, 0, 8))
        self.assertEqual((p["display_w"], p["display_h"]), (320, 240))
        self.assertAlmostEqual(p["fps"], 15.0, places=1)
        self.assertAlmostEqual(p["duration"], 4.0, delta=0.3)
        self.assertFalse(p["vfr"])
        self.assertGreater(p["bytes"], 1000)

    def test_rotation_tag(self):
        out = self.tmp / "rot.mp4"
        # ffmpeg 4.x writes the display matrix from a "rotate" tag when re-muxing; 6.x wants -display_rotation instead
        for pre, post in (((), ("-metadata:s:v:0", "rotate=90")), (("-display_rotation", "270"), ())):
            ok, _ = ffmpeg(*pre, "-i", str(self.base), "-c", "copy", *post, str(out))
            if ok and rp.probe_video(out)["rotation"] in (90, 270):
                break
        else:
            self.skipTest("this ffmpeg cannot write a rotation tag")
        p = rp.probe_video(out)
        self.assertEqual((p["w"], p["h"]), (320, 240))                     # as stored
        self.assertEqual((p["display_w"], p["display_h"]), (240, 320))     # width and height swap for the viewer

    def test_variable_frame_rate_is_flagged(self):
        out = self.tmp / "vfr.mp4"
        for flag in ("-fps_mode", "-vsync"):
            if make_clip(out, seconds=8, rate=25, post=("-vf", "select='lt(mod(n,10),5)'", flag, "vfr")):
                break
        else:
            self.skipTest("this ffmpeg cannot make a variable-rate clip")
        p = rp.probe_video(out)
        self.assertTrue(p["vfr"], p)

    def test_ten_bit_depth_is_recorded(self):
        out = self.tmp / "10bit.mp4"
        if not make_clip(out, pix="yuv420p10le", post=("-profile:v", "high10")):
            self.skipTest("this libx264 has no 10-bit support")
        self.assertEqual(rp.probe_video(out)["bit_depth"], 10)

    def test_too_short(self):
        out = self.tmp / "short.mp4"
        make_clip(out, seconds=1)
        with self.assertRaises(rp.PipelineError) as cm:
            rp.probe_video(out)
        self.assertIn("only 1.0 s long", str(cm.exception))
        self.assertEqual(cm.exception.probe["w"], 320)             # what was learned is kept for worker.json

    def test_garbage_file(self):
        out = self.tmp / "junk.mp4"
        out.write_bytes(os.urandom(5000))
        with self.assertRaises(rp.PipelineError) as cm:
            rp.probe_video(out)
        self.assertIn("not a readable video", str(cm.exception))

    def test_truncated_file(self):
        out = self.tmp / "cut.mp4"
        out.write_bytes(self.base.read_bytes()[:600])
        with self.assertRaises(rp.PipelineError):
            rp.probe_video(out)

    def test_empty_and_missing_file(self):
        empty = self.tmp / "empty.mp4"
        empty.write_bytes(b"")
        for path in (empty, self.tmp / "nope.mp4"):
            with self.assertRaises(rp.PipelineError):
                rp.probe_video(path)

    def test_audio_only_has_no_video_stream(self):
        out = self.tmp / "tone.m4a"
        ok, _ = ffmpeg("-f", "lavfi", "-i", "sine=duration=4", "-c:a", "aac", str(out))
        if not ok:
            self.skipTest("no aac encoder")
        with self.assertRaises(rp.PipelineError) as cm:
            rp.probe_video(out)
        self.assertIn("no video stream", str(cm.exception))


class ResourceChoiceTests(unittest.TestCase):
    def test_detector_size_rule(self):
        for w, h, want in ((7680, 4320, 2560), (4320, 7680, 2560), (6000, 3376, 1920), (3840, 2160, 1920),
                           (3799, 2000, 1280), (1920, 1080, 1280), (320, 240, 1280), (0, 0, 2560)):
            self.assertEqual(rp.choose_imgsz(w, h), want, (w, h))

    def test_quota_from_runpod_variable_first(self):
        with mock.patch.dict(os.environ, {"RUNPOD_CPU_COUNT": "9"}):
            self.assertEqual(rp.cpu_quota(), 9)
        with mock.patch.dict(os.environ, {"RUNPOD_CPU_COUNT": ""}):
            self.assertGreaterEqual(rp.cpu_quota(), 1)

    def test_child_env_has_no_secrets_and_sized_threads(self):
        with mock.patch.dict(os.environ, {"DASHSCOPE_API_KEY": "k", "QWEN_BASE_URL": "u", "GPU_LINK_SECRET": "s"}):
            env = rp.child_env(6, 9)
        for k in ("DASHSCOPE_API_KEY", "QWEN_BASE_URL", "GPU_LINK_SECRET"):
            self.assertNotIn(k, env)
        self.assertEqual((env["OMP_NUM_THREADS"], env["FIELDTEST_CPUS"]), ("6", "9"))


# ------------------------------------------------------------------------------------------------ run_pipeline.main

@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg/ffprobe not installed")
class RunPipelineFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.clip = cls.tmp / "clip.mp4"
        if not make_clip(cls.clip, seconds=4):
            raise unittest.SkipTest("this ffmpeg cannot make a test clip")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.out = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.out, ignore_errors=True)
        self.real = (rp.run_cmd, rp.decode_check, rp.gpu_info, rp.library_versions)
        self.addCleanup(lambda: [setattr(rp, n, v) for n, v in zip(("run_cmd", "decode_check", "gpu_info", "library_versions"),
                                                                    self.real)])
        os.environ.pop("FAKE_FAIL", None)

    def go(self, *argv, video=None, decode_results=None, opts=None):
        calls = fake_ns()["install"](rp, decode_results)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = rp.main(["--repo", str(ROOT), "--video", str(video or self.clip), "--out", str(self.out),
                            "--opts-json", json.dumps(opts or {}), *argv])
        worker = json.loads((self.out / "run" / "worker.json").read_text())
        return code, worker, calls, buf.getvalue()

    def test_normal_run(self):
        code, w, calls, text = self.go()
        self.assertEqual(code, 0, w)
        self.assertTrue(w["ok"])
        self.assertEqual([c["stage"] for c in calls][:2], ["harvest", "background"])
        self.assertEqual(w["input"]["w"], 320)
        self.assertEqual(w["decoder"], "cuda")
        self.assertNotIn("transcoded", w)
        self.assertEqual(calls[0]["cpus"], str(rp.cpu_quota()))
        for line in ("@@progress probe 100%", "@@progress harvest 50%", "@@progress harvest 100%", "@@progress report 100%"):
            self.assertIn(line, text)
        self.assertTrue(all(s["seconds"] >= 0 for s in w["stages"].values()))

    def test_plates_failure_is_a_warning(self):
        os.environ["FAKE_FAIL"] = "plates"
        code, w, calls, _ = self.go()
        self.assertEqual(code, 0)
        self.assertEqual(w["stages"]["plates"]["exit"], 1)
        self.assertIn("rules", w["stages"])
        self.assertTrue(any("plates" in x for x in w["warnings"]))

    def test_no_gpu_fails_fast(self):
        calls = fake_ns()["install"](rp)
        rp.gpu_info = lambda: ""
        with contextlib.redirect_stdout(io.StringIO()):
            code = rp.main(["--repo", str(ROOT), "--video", str(self.clip), "--out", str(self.out)])
        self.assertEqual(code, 1)
        self.assertEqual(calls, [])
        self.assertIn("no GPU", json.loads((self.out / "run" / "worker.json").read_text())["failure"])

    def test_cpu_allowed_for_tests(self):
        calls = fake_ns()["install"](rp)
        rp.gpu_info = lambda: ""
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(rp.main(["--repo", str(ROOT), "--video", str(self.clip), "--out", str(self.out), "--allow-cpu"]), 0)

    def test_short_input_is_a_clear_error_and_nothing_runs(self):
        short = self.tmp / "short.mp4"
        make_clip(short, seconds=1)
        code, w, calls, _ = self.go(video=short)
        self.assertEqual(code, 1)
        self.assertFalse(w["ok"])
        self.assertIn("only 1.0 s long", w["failure"])
        self.assertEqual(calls, [])

    def test_undecodable_video_is_converted_once(self):
        bad = {"ok": False, "kind": "decode", "error": "cannot open video"}
        good = {"ok": True, "kind": "decode", "decoder": "ffmpeg", "decode_fps": 12.5, "decoder_log": ["cuda: no"], "seek_exact": True}
        code, w, calls, text = self.go(decode_results=[bad, good])
        self.assertEqual(code, 0, w)
        self.assertEqual((w["decode_fps"], w["decoder_log"]), (12.5, ["cuda: no"]))   # from the check on the converted copy
        self.assertEqual((w["transcoded"]["to"], w["transcoded"]["w"], w["transcoded"]["h"]), ("h264", 320, 240))
        self.assertTrue((self.out / "converted.mp4").is_file())
        harvest = calls[0]["args"]
        self.assertTrue(harvest[harvest.index("--video") + 1].endswith("converted.mp4"))
        self.assertTrue(any("converted" in x for x in w["warnings"]))

    def test_still_undecodable_after_conversion_fails(self):
        bad = {"ok": False, "kind": "decode", "error": "cannot open video"}
        code, w, calls, _ = self.go(decode_results=[bad, bad])
        self.assertEqual(code, 1)
        self.assertIn("cannot be decoded", w["failure"])
        self.assertEqual(calls, [])

    def test_broken_environment_is_not_blamed_on_the_video(self):
        env_bad = {"ok": False, "kind": "env", "error": "ModuleNotFoundError: cv2"}
        code, w, calls, _ = self.go(decode_results=[env_bad])
        self.assertEqual(code, 1)
        self.assertIn("environment", w["failure"])
        self.assertNotIn("transcoded", w)

    def test_forced_transcode(self):
        code, w, calls, _ = self.go("--transcode", "force")
        self.assertEqual(code, 0, w)
        self.assertIn("transcoded", w)

    # ---- time budget: a fake clock that each stage advances by a set number of seconds
    def budget_run(self, budget, seconds, exit_codes=None):
        clock = {"t": 1_000_000.0}
        fake_time = types.SimpleNamespace(time=lambda: clock["t"], strftime=time.strftime, gmtime=time.gmtime)
        calls = fake_ns()["install"](rp)
        inner = rp.run_cmd
        exit_codes = exit_codes or {}

        def advancing(cmd, cwd, env, on_line=None, timeout=None):
            rc = inner(cmd, cwd, env, on_line, timeout)
            stage = next((c for c in cmd if c in rp.STAGES_BEFORE_RULES + rp.STAGES_AFTER_RULES + ("harvest",)), "harvest")
            clock["t"] += seconds.get(stage, 0)
            return exit_codes.get(stage, rc)

        rp.run_cmd = advancing
        with mock.patch.object(rp, "time", fake_time), contextlib.redirect_stdout(io.StringIO()):
            code = rp.main(["--repo", str(ROOT), "--video", str(self.clip), "--out", str(self.out),
                            "--opts-json", json.dumps({"time_budget_s": budget})])
        return code, json.loads((self.out / "run" / "worker.json").read_text()), calls

    def test_no_new_stage_after_eighty_percent_of_the_budget(self):
        code, w, calls = self.budget_run(100, {"harvest": 30, "background": 30, "roadmarks": 30})
        self.assertEqual([c["stage"] for c in calls], ["harvest", "background", "roadmarks"])
        self.assertEqual(w["skipped"], ["roadrules", "plates", "indicators", "rules", "render", "report"])
        self.assertEqual(code, 1)                       # no rules stage, so no events
        self.assertFalse(w["ok"])
        self.assertIn("before the rules stage", w["failure"])
        self.assertTrue(any("skipped for lack of time" in x for x in w["warnings"]))
        self.assertAlmostEqual(calls[0]["timeout"], 97.0, places=1)    # kill time = 97 % of the budget
        self.assertAlmostEqual(calls[1]["timeout"], 67.0, places=1)    # what is left after harvest's 30 s

    def test_rules_done_but_render_and_report_skipped_is_still_a_result(self):
        code, w, calls = self.budget_run(100, {"harvest": 10, "rules": 75})
        self.assertEqual(code, 0, w)
        self.assertTrue(w["ok"])
        self.assertEqual(w["skipped"], ["render", "report"])
        self.assertTrue(any("render, report" in x for x in w["warnings"]))

    def test_enough_time_skips_nothing(self):
        code, w, calls = self.budget_run(100, {s: 5 for s in ("harvest", "background", "plates", "rules", "render")})
        self.assertEqual((code, w["skipped"]), (0, []))

    def test_harvest_stopped_by_the_budget(self):
        code, w, calls = self.budget_run(100, {"harvest": 98}, exit_codes={"harvest": 124})
        self.assertEqual(code, 1)
        self.assertIn("ran out during harvest", w["failure"])
        self.assertEqual(w["stages"]["harvest"]["exit"], 124)
        self.assertEqual(w["skipped"], ["report"])

    def test_no_time_left_before_harvest(self):
        clock = {"t": 0.0}

        def late_time():
            clock["t"] += 90                            # every look at the clock costs 90 s
            return clock["t"]

        fake_time = types.SimpleNamespace(time=late_time, strftime=time.strftime, gmtime=time.gmtime)
        calls = fake_ns()["install"](rp)
        with mock.patch.object(rp, "time", fake_time), contextlib.redirect_stdout(io.StringIO()):
            code = rp.main(["--repo", str(ROOT), "--video", str(self.clip), "--out", str(self.out),
                            "--opts-json", json.dumps({"time_budget_s": 100})])
        self.assertEqual(code, 1)
        self.assertEqual(calls, [])
        self.assertIn("time budget was used up", json.loads((self.out / "run" / "worker.json").read_text())["failure"])

    def test_run_cmd_kills_a_child_that_outlives_its_time(self):
        lines = []
        t0 = time.time()
        rc = rp.run_cmd([sys.executable, "-c", "import time; print('hi', flush=True); time.sleep(60)"], None, None,
                        lines.append, 1.0)
        self.assertEqual(rc, 124)
        self.assertEqual(lines, ["hi"])
        self.assertLess(time.time() - t0, 20)

    def test_run_cmd_returns_the_exit_code(self):
        self.assertEqual(rp.run_cmd([sys.executable, "-c", "raise SystemExit(3)"], None, None, None, 30), 3)
        self.assertEqual(rp.run_cmd([sys.executable, "-c", "pass"], None, None), 0)

    def test_bad_opts_json(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(rp.main(["--repo", str(ROOT), "--video", "x", "--out", str(self.out), "--opts-json", "[1]"]), 2)


# ------------------------------------------------------------------------------------------------ start.sh, requirements, manifest

class DeployFilesTests(unittest.TestCase):
    def manifest(self):
        return [l.strip() for l in (SERVERLESS / "bundle_manifest.txt").read_text().splitlines() if l.strip()]

    def expand(self):
        files = set()
        for pat in self.manifest():
            files |= {Path(f).as_posix() for f in glob.glob(pat, root_dir=str(ROOT), recursive=True)}
        return files

    def test_start_sh_parses(self):
        r = subprocess.run(["bash", "-n", str(SERVERLESS / "start.sh")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_start_sh_pip_list_mirrors_requirements_txt(self):
        text = (SERVERLESS / "start.sh").read_text()
        block = re.search(r"REQS=\(\n(.*?)\n\)", text, re.S).group(1)
        inline = [l.strip().strip('"') for l in block.splitlines() if l.strip()]
        listed = [l.strip() for l in (SERVERLESS / "requirements.txt").read_text().splitlines()
                  if l.strip() and not l.lstrip().startswith("#")]
        self.assertEqual(inline, listed)

    def test_requirements_pin_what_pod_setup_pins(self):
        reqs = (SERVERLESS / "requirements.txt").read_text()
        self.assertIn("ultralytics==8.4.187", reqs)
        self.assertIn("onnxruntime-gpu==1.22.0", reqs)

    def test_start_sh_does_not_assume_its_own_path(self):
        """The endpoint downloads it to /tmp/worker_start.sh (the image has its own /start.sh)."""
        text = (SERVERLESS / "start.sh").read_text()
        code = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
        for needle in ("/start.sh", "$0", "BASH_SOURCE", "dirname"):
            self.assertNotIn(needle, code)
        with tempfile.TemporaryDirectory() as d:
            copy = Path(d) / "worker_start.sh"
            copy.write_text(text)
            self.assertEqual(subprocess.run(["bash", "-n", str(copy)]).returncode, 0)

    def test_start_sh_fetches_handler_from_the_site_and_execs_it(self):
        text = (SERVERLESS / "start.sh").read_text()
        self.assertIn("SITE_BASE_URL:-https://trafficbd.me", text)
        self.assertIn("/worker/handler.py", text)
        self.assertRegex(text, r"exec .*handler\.py")

    def test_manifest_never_ships_private_or_heavy_things(self):
        for pat in self.manifest():
            for bad in (".env", ".db", "data/", "Dataset02", ".claude", "deploy/", "tests/", "API", "ADMIN_PASSWORD", "*.mp4"):
                self.assertNotIn(bad, pat, pat)
        shipped = self.expand()
        for f in shipped:
            self.assertFalse(f.startswith(("tests/", "deploy/", "data/", ".claude/", "Dataset02/")), f)
            self.assertNotIn(".env", f)

    def test_every_manifest_entry_matches_something(self):
        for pat in self.manifest():
            self.assertTrue(glob.glob(pat, root_dir=str(ROOT), recursive=True), f"{pat} matches no file")

    def test_manifest_covers_everything_the_pipeline_imports(self):
        """Walk the imports of tools/field_test.py and every fieldtest module (stages load by name, so all of them count)
        and check each project file they reach is in the manifest: a missing one would crash on the worker."""
        local = {"surveillance", "violations", "vehicle_tracker", "tools"}
        shipped = {str(ROOT / f) for f in self.expand()}

        def resolve(mod):
            p = ROOT.joinpath(*mod.split("."))
            if p.with_suffix(".py").is_file():
                return [p.with_suffix(".py")]
            return [p / "__init__.py"] if (p / "__init__.py").is_file() else []

        todo = [ROOT / "tools" / "field_test.py"] + sorted((ROOT / "surveillance" / "fieldtest").rglob("*.py"))
        seen = set()
        while todo:
            f = todo.pop()
            if f in seen or "__pycache__" in f.parts:
                continue
            seen.add(f)
            pkg = f.relative_to(ROOT).parts[:-1]
            for n in ast.walk(ast.parse(f.read_text())):
                mods = []
                if isinstance(n, ast.Import):
                    mods = [a.name for a in n.names]
                elif isinstance(n, ast.ImportFrom):
                    base = ".".join(list(pkg[:len(pkg) - (n.level - 1)]) + ([n.module] if n.module else [])) if n.level \
                        else n.module
                    mods = [base] + [f"{base}.{a.name}" for a in n.names]
                for m in mods:
                    if m and m.split(".")[0] in local:
                        parts = m.split(".")
                        for i in range(1, len(parts) + 1):
                            todo += resolve(".".join(parts[:i]))
        missing = sorted(str(f.relative_to(ROOT)) for f in seen if str(f) not in shipped)
        self.assertEqual(missing, [], "imported by the pipeline but not in serverless/bundle_manifest.txt")

    def test_manifest_has_the_models_and_the_worker_files(self):
        m = set(self.manifest())
        for need in ("bd_vehicles_best.pt", "models/plate_detector.onnx", "models/bd_plate_chars.pt",
                     "models/bd_plate_ocr_v4_best.pt", "models/helmet_cls.pt", "tools/field_test.py", "serverless/*.py",
                     "serverless/requirements.txt"):
            self.assertIn(need, m)

    def test_required_files_are_in_the_manifest(self):
        shipped = self.expand()
        for f in handler.REQUIRED_FILES + (handler.HELMET_FILE,):
            self.assertIn(f, shipped)


if __name__ == "__main__":
    unittest.main()
