"""Plate labelling: which plates are shown, the road split, answers on disk, and the web page's security rules."""
import asyncio
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from surveillance.fieldtest import label_server as S  # noqa: E402
from surveillance.fieldtest import labelling as L  # noqa: E402
from surveillance.fieldtest import ocr_v4  # noqa: E402
from tools import label_plates as cli  # noqa: E402


def asgi_call(app, method, path, headers=None, body=b""):
    """Call the app in-process (httpx, and so TestClient, is not installed). Returns (status, headers, body)."""
    path, _, query = path.partition("?")
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
             "method": method, "scheme": "https", "path": path, "raw_path": path.encode(),
             "query_string": query.encode(), "root_path": "", "client": ("198.51.100.7", 50000),
             "server": ("testserver", 443),
             "headers": [(b"host", b"testserver")] + [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]}
    sent = []

    async def run():
        pending = [{"type": "http.request", "body": body, "more_body": False}]
        finished = asyncio.Event()

        async def receive():
            if pending:
                return pending.pop(0)
            await finished.wait()
            return {"type": "http.disconnect"}

        async def send(msg):
            sent.append(msg)
            if msg["type"] == "http.response.body" and not msg.get("more_body"):
                finished.set()

        await app(scope, receive, send)

    asyncio.run(run())
    start = next(m for m in sent if m["type"] == "http.response.start")
    hdrs = {}
    for k, v in start["headers"]:
        hdrs.setdefault(k.decode().lower(), []).append(v.decode())
    return start["status"], hdrs, b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")


def plate_record(tid, width, first=0, last=100, best=90, text=None, conf=0.0, mixed=False, other=None):
    reads = {"raw": {"text": text, "confidence": conf}, "fused": {"text": other or text, "confidence": conf / 2},
             "final": {"text": None, "confidence": 0.1}}
    return {"source_plate_px": width, "frames": [first, last], "raw_frame": best, "cls": "Car",
            "mixed_vehicles_suspected": mixed, "id_switch_suspected": False, "ocr": reads,
            "images": {k: f"plates/best/{tid}_{k}.png" for k in L.KINDS}}


def make_video(results, name, records):
    best = results / name / "plates" / "best"
    best.mkdir(parents=True)
    for tid in records:
        for k in L.KINDS:
            cv2.imwrite(str(best / f"{tid}_{k}.png"), np.full((20, 60, 3), 200, np.uint8))
    (results / name / "plates" / "plates.json").write_text(json.dumps(records))


class Scratch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.results, self.labels, self.config = base / "results", base / "labels", base / "config"
        # incoming roads (biggest plate late) and outgoing roads (biggest plate early); sizes decide the split
        make_video(self.results, "inA", {str(t): plate_record(t, 80 + t, best=95, text="DHAKA METRO-GA 31-3669", conf=0.9)
                                         for t in range(1, 7)})
        make_video(self.results, "inB", {str(t): plate_record(t, 100, best=95) for t in range(1, 4)})
        make_video(self.results, "outA", {str(t): plate_record(t, 120, best=5) for t in range(1, 6)})
        make_video(self.results, "outB", {str(t): plate_record(t, 150, best=5) for t in range(1, 3)})
        videos = L.survey(self.results, ["inA", "inB", "outA", "outB"])
        L.save_split(self.labels / "split.json", videos, L.choose_split(videos))
        self.split_info = L.load_split(self.labels / "split.json")

    def tearDown(self):
        self.tmp.cleanup()


class Choosing(Scratch):
    def test_direction_from_where_the_biggest_plate_appears(self):
        recs = L.read_plates(self.results, "inA")
        self.assertEqual(L.direction(recs), "incoming")
        self.assertEqual(L.direction(L.read_plates(self.results, "outA")), "outgoing")

    def test_split_by_road_smallest_of_each_direction_is_scored(self):
        split = {v: i["split"] for v, i in self.split_info["videos"].items()}
        self.assertEqual(split, {"inA": "train", "inB": "test", "outA": "train", "outB": "val"})

    def test_too_few_roads_is_refused(self):
        with self.assertRaises(ValueError):
            L.choose_split({"a": {"plates": 3, "direction": "incoming"}, "b": {"plates": 4, "direction": "outgoing"}})

    def test_only_plates_a_person_could_read_on_single_vehicle_tracks(self):
        recs = {"1": plate_record(1, 59), "2": plate_record(2, 61), "3": plate_record(3, 200, mixed=True),
                "x/../4": plate_record(4, 200), "5": plate_record(5, 1107)}       # 1107 px: a bus name board
        self.assertEqual([t for t, r in recs.items() if L.labelable(r)], ["2", "x/../4"])
        make_video(self.results, "odd", recs)
        info = {"min_width_px": 60, "videos": {"odd": {"split": "train"}}}
        self.assertEqual(sorted(L.build_items(self.results, info)), ["odd~2"])     # bad track id dropped

    def test_image_paths_must_stay_in_the_video_folder(self):
        rec = plate_record(1, 100)
        rec["images"]["raw"] = "../../../../etc/passwd"
        make_video(self.results, "evil", {"1": rec})
        info = {"min_width_px": 60, "videos": {"evil": {"split": "train"}}}
        self.assertEqual(L.build_items(self.results, info), {})

    def test_blind_order_spreads_over_widths_and_train_puts_hard_plates_first(self):
        items = L.build_items(self.results, self.split_info)
        test = L.order(items, "test")
        self.assertEqual(sorted(test), sorted(i for i in items if items[i].split == "test"))
        self.assertEqual(L.order(items, "test"), test)                             # same order every run
        train = L.order(items, "train")
        hard = [i for i in train if items[i].v4_text is None]                       # outA: the model read nothing
        self.assertTrue(set(train[:4]) <= set(hard))

    def test_v4_reading_and_disagreement(self):
        items = L.build_items(self.results, self.split_info)
        it = items["inA~1"]
        self.assertEqual((it.v4_text, it.v4_conf, it.v4_disagree), ("DHAKA METRO-GA 31-3669", 0.9, False))
        make_video(self.results, "dis", {"1": plate_record(1, 100, text="DHAKA-GA 11-1111", conf=0.5,
                                                           other="DHAKA-GA 11-1117")})
        info = {"min_width_px": 60, "videos": {"dis": {"split": "train"}}}
        self.assertTrue(L.build_items(self.results, info)["dis~1"].v4_disagree)


class Answers(unittest.TestCase):
    def test_classes_match_the_team_model(self):
        self.assertEqual(set(L.LETTERS), ocr_v4.LETTERS)
        self.assertEqual(len(L.DISTRICTS), 64)
        weights = ROOT / "models" / "bd_plate_ocr_v4_best.pt"
        if weights.exists():
            import torch
            names = torch.load(weights, map_location="cpu", weights_only=False)["model"].names.values()
            self.assertEqual({n for n in names if ocr_v4.kind(n) == "district"}, set(L.DISTRICTS))

    def test_suggestion_fills_only_unambiguous_letters(self):
        s = L.suggestion("DHAKA METRO-GA 31-3669")
        self.assertEqual((s["district"], s["metro"], s["letter"], s["digits"]), ("Dhaka", "yes", "Ga", "313669"))
        s = L.suggestion("COX'S BAZAR-THA 11-2233")
        self.assertEqual((s["district"], s["metro"], s["letter"]), ("Cox's Bazar", "no", ""))
        self.assertEqual(sorted(s["letter_choices"]), ["THA", "Tha"])
        self.assertIsNone(L.suggestion("?-?  1-2"))
        self.assertEqual(L.suggestion("?-? 11-2222")["district"], "?")
        self.assertIsNone(L.suggestion(None))

    def test_clean_label(self):
        ok = L.clean_label({"status": "ok", "district": "Dhaka", "metro": "yes", "letter": "Ga", "digits": "১২-৩৪৫৬"})
        self.assertEqual(ok["digits"], "123456")
        self.assertEqual(L.plate_text(ok), "DHAKA METRO-GA 12-3456")
        unsure = L.clean_label({"status": "ok", "district": "?", "metro": "?", "letter": "?", "digits": "123456"})
        self.assertEqual(L.plate_text(unsure), "? METRO?-? 12-3456")
        for bad in ({"status": "ok", "district": "Dhaka", "metro": "yes", "letter": "Ga", "digits": "12345"},
                    {"status": "ok", "district": "Atlantis", "metro": "yes", "letter": "Ga", "digits": "123456"},
                    {"status": "ok", "district": "Dhaka", "metro": "maybe", "letter": "Ga", "digits": "123456"},
                    {"status": "ok", "district": "Dhaka", "metro": "yes", "letter": "Zz", "digits": "123456"},
                    {"status": "sure"}, None):
            with self.assertRaises(ValueError):
                L.clean_label(bad)
        self.assertEqual(L.clean_label({"status": "unreadable", "digits": "999999"})["digits"], None)


class Store(unittest.TestCase):
    def test_newest_wins_and_a_cut_line_is_skipped_then_repaired(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "plates.jsonl"
            path.write_text('{"id":"a~1","status":"ok"}\n{"id":"a~2","sta')
            store = L.LabelStore(path)
            self.assertEqual((list(store.latest), store.bad_lines), (["a~1"], 1))
            store.add({"id": "a~1", "status": "unreadable"})
            again = L.LabelStore(path)
            self.assertEqual(again.get("a~1")["status"], "unreadable")
            self.assertEqual(again.bad_lines, 1)

    def test_backup_only_when_changed(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "plates.jsonl"
            self.assertIsNone(L.backup(path))
            path.write_text('{"id":"a~1"}\n')
            self.assertIsNotNone(L.backup(path))
            self.assertIsNone(L.backup(path))


class Secrets(unittest.TestCase):
    def test_password_hash(self):
        rec = S.hash_password("correct horse battery")
        self.assertTrue(S.check_password("correct horse battery", rec))
        self.assertFalse(S.check_password("correct horse batterY", rec))
        self.assertFalse(S.check_password(None, rec))
        self.assertNotIn("correct", json.dumps(rec))
        self.assertRegex(S.new_password(), r"^([a-z2-9]{4}-){4}[a-z2-9]{4}$")

    def test_private_files_and_certificates(self):
        from cryptography import x509
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "cfg"
            S.save_auth(S.hash_password("x" * 20), cfg)
            self.assertEqual(stat.S_IMODE(os.stat(cfg / "auth.json").st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(os.stat(cfg).st_mode), 0o700)
            fp = S.make_certs(["localhost", "127.0.0.1", "192.168.1.50", "plates.example.net"], cfg)
            self.assertEqual(sorted(p.name for p in cfg.iterdir()),
                             ["auth.json", "ca.crt", "cert.json", "server.crt", "server.key"])   # no CA key
            self.assertEqual(stat.S_IMODE(os.stat(cfg / "server.key").st_mode), 0o600)
            ca = x509.load_pem_x509_certificate((cfg / "ca.crt").read_bytes())
            leaf = x509.load_pem_x509_certificate((cfg / "server.crt").read_bytes())
            self.assertEqual(S.fingerprint(ca), fp)
            leaf.verify_directly_issued_by(ca)
            san = leaf.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
            self.assertIn("plates.example.net", san.get_values_for_type(x509.DNSName))
            self.assertIn("192.168.1.50", [str(ip) for ip in san.get_values_for_type(x509.IPAddress)])
            self.assertFalse(leaf.extensions.get_extension_for_class(x509.BasicConstraints).value.ca)

    def test_plain_http_only_on_this_computer(self):
        self.assertTrue(cli.is_loopback("127.0.0.1"))
        self.assertTrue(cli.is_loopback("localhost"))
        self.assertFalse(cli.is_loopback("0.0.0.0"))
        self.assertFalse(cli.is_loopback("192.168.1.50"))
        with self.assertRaises(SystemExit):
            cli.main(["serve", "--plain", "--bind", "0.0.0.0"])

    def test_limiter(self):
        t = [1000.0]
        lim = S.Limiter(clock=lambda: t[0])
        for _ in range(S.PER_IP[0]):
            self.assertEqual(lim.retry_after("a"), 0)
            lim.failed("a")
        self.assertGreater(lim.retry_after("a"), 0)
        self.assertEqual(lim.retry_after("b"), 0)
        t[0] += S.PER_IP[1] + 1
        self.assertEqual(lim.retry_after("a"), 0)

    def test_sessions_expire(self):
        t = [0.0]
        ses = S.Sessions(clock=lambda: t[0])
        tok = ses.create()
        self.assertTrue(ses.valid(tok))
        t[0] += S.IDLE + 1
        self.assertFalse(ses.valid(tok))
        self.assertFalse(ses.valid("not-a-token"))


class Http(Scratch):
    PASSWORD = "test-password-123456"

    def setUp(self):
        super().setUp()
        self.app = S.create_app(self.results, self.labels, auth=S.hash_password(self.PASSWORD), config=self.config,
                                fail_delay=0)

    def call(self, method, path, body=None, cookie=None, extra=None):
        headers = dict(extra or {})
        if cookie:
            headers["cookie"] = f"{S.COOKIE}={cookie}"
        data = b""
        if body is not None:
            data = json.dumps(body).encode()
            headers.setdefault("content-type", "application/json")
            headers.setdefault("content-length", str(len(data)))
        status, hdrs, raw = asgi_call(self.app, method, path, headers, data)
        try:
            out = json.loads(raw)
        except ValueError:
            out = raw
        return status, hdrs, out

    def login(self, password=None):
        return self.call("POST", "/api/login", {"password": password or self.PASSWORD}, extra={"x-label": "1"})

    def cookie(self):
        status, hdrs, _ = self.login()
        self.assertEqual(status, 200)
        return hdrs["set-cookie"][0].split(";")[0].split("=", 1)[1]

    def test_everything_needs_a_session(self):
        self.assertEqual(self.call("GET", "/")[0], 303)
        for path in ("/api/summary", "/api/next?split=test", "/api/item/inA~1", "/img/inA~1/raw"):
            self.assertEqual(self.call("GET", path)[0], 401, path)
        self.assertEqual(self.call("POST", "/api/label", {"id": "inA~1", "status": "unreadable"},
                                   extra={"x-label": "1"})[0], 401)
        self.assertEqual(self.call("GET", "/login")[0], 200)

    def test_login_cookie_flags_and_limits(self):
        status, hdrs, _ = self.login()
        cookie = hdrs["set-cookie"][0]
        self.assertTrue(cookie.startswith(S.COOKIE + "="))
        for flag in ("HttpOnly", "Secure", "SameSite=strict", "Path=/"):
            self.assertIn(flag.lower(), cookie.lower())
        for _ in range(S.PER_IP[0]):
            self.assertEqual(self.login("wrong-password")[0], 401)
        self.assertEqual(self.login()[0], 429)                      # even the right password waits now

    def test_posts_need_the_page_header_and_same_site(self):
        c = self.cookie()
        body = {"id": "inA~1", "status": "unreadable"}
        self.assertEqual(self.call("POST", "/api/label", body, c)[0], 403)
        self.assertEqual(self.call("POST", "/api/label", body, c, {"x-label": "1", "sec-fetch-site": "cross-site"})[0], 403)
        self.assertEqual(self.call("POST", "/api/login", {"password": self.PASSWORD})[0], 403)
        self.assertEqual(self.call("POST", "/api/label", body, c, {"x-label": "1", "sec-fetch-site": "same-origin"})[0], 200)

    def test_security_headers(self):
        _, hdrs, _ = self.call("GET", "/login")
        self.assertIn("frame-ancestors 'none'", hdrs["content-security-policy"][0])
        self.assertNotIn("unsafe-inline", hdrs["content-security-policy"][0])
        self.assertEqual(hdrs["x-content-type-options"], ["nosniff"])
        self.assertEqual(hdrs["cache-control"], ["no-store"])
        self.assertNotIn("server", hdrs)
        self.assertEqual(self.call("GET", "/docs")[0], 404)
        self.assertEqual(self.call("GET", "/openapi.json")[0], 404)

    def test_no_path_from_the_client(self):
        c = self.cookie()
        self.assertEqual(self.call("GET", "/img/inA~1/raw", cookie=c)[0], 200)
        for path in ("/img/inA~1/sheet", "/img/nope~1/raw", "/img/inA~1/..%2f..%2fplates.json",
                     "/static/../labelling.py", "/static/label_server.py", "/static/index.html"):
            self.assertEqual(self.call("GET", path, cookie=c)[0], 404, path)

    def test_blind_sets_hide_the_model_reading_and_answers_are_saved(self):
        c = self.cookie()
        status, _, summary = self.call("GET", "/api/summary", cookie=c)
        self.assertEqual({s["name"]: s["total"] for s in summary["splits"]}, {"test": 3, "val": 2, "train": 11})
        _, _, it = self.call("GET", "/api/next?split=test", cookie=c)
        self.assertTrue(it["blind"])
        self.assertIsNone(it["suggestion"])
        _, _, tr = self.call("GET", "/api/item/inA~1", cookie=c)
        self.assertEqual(tr["suggestion"]["digits"], "313669")
        answer = {"id": "inA~1", "status": "ok", "district": "Dhaka", "metro": "yes", "letter": "Ga",
                  "digits": "31-3669", "ms": 4200}
        status, _, out = self.call("POST", "/api/label", answer, c, {"x-label": "1"})
        self.assertEqual((status, out["done"]), (200, 1))
        bad = dict(answer, digits="31-366")
        self.assertEqual(self.call("POST", "/api/label", bad, c, {"x-label": "1"})[0], 400)
        rec = json.loads((self.labels / "plates.jsonl").read_text().splitlines()[-1])
        self.assertEqual((rec["text"], rec["mode"], rec["v4_digits_same"], rec["ms"]),
                         ("DHAKA METRO-GA 31-3669", "check", True, 4200))
        _, _, again = self.call("GET", "/api/item/inA~1", cookie=c)
        self.assertEqual(again["label"]["digits"], "313669")

    def test_next_wraps_round_and_finishes(self):
        c = self.cookie()
        seen = []
        _, _, it = self.call("GET", "/api/next?split=val", cookie=c)
        while not it.get("finished"):
            seen.append(it["id"])
            self.call("POST", "/api/label", {"id": it["id"], "status": "not_plate"}, c, {"x-label": "1"})
            _, _, it = self.call("GET", f"/api/next?split=val&after={it['pos']}", cookie=c)
        self.assertEqual(sorted(seen), ["outB~1", "outB~2"])
        self.assertEqual((it["done"], it["total"]), (2, 2))

    def test_big_bodies_are_refused(self):
        status, _, _ = self.call("POST", "/api/login", {"password": "x" * 9000}, extra={"x-label": "1"})
        self.assertEqual(status, 413)

    def test_logout(self):
        c = self.cookie()
        self.assertEqual(self.call("POST", "/api/logout", {}, c, {"x-label": "1"})[0], 200)
        self.assertEqual(self.call("GET", "/api/summary", cookie=c)[0], 401)


if __name__ == "__main__":
    unittest.main()
