"""The Qwen reviewer: what it asks, how it reads the answer, and where each case goes.

No test here reaches the network: surveillance.vlm_review._http_post is replaced. The cases are real rows in a
scratch store with real (tiny) pictures and clip on the disk, because the evidence is read and sealed for real.
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from surveillance import citation as cit  # noqa: E402
from surveillance import registry  # noqa: E402
from surveillance import vlm_review as vr  # noqa: E402
from surveillance.store import Store  # noqa: E402

PLATE = "DHAKA METRO-GA 12-3456"
GOOD = {"verdict": "violation", "confidence": 0.93,
        "police_note": "The motorcycle rides against the flow on the left carriageway.",
        "driver_explanation": "Your vehicle was driven against the direction of the other traffic on its side of "
                              "the road. Driving the wrong way is against the traffic rules."}


def reply(obj, tokens=1234, fence=False):
    """A chat-completion body as text, the way the endpoint returns it."""
    content = obj if isinstance(obj, str) else json.dumps(obj)
    if fence:
        content = "```json\n" + content + "\n```"
    return 200, json.dumps({"choices": [{"message": {"content": content}}], "usage": {"total_tokens": tokens}})


class Scratch(unittest.TestCase):
    ENV = {"DASHSCOPE_API_KEY": "test-key-not-real", "QWEN_BASE_URL": "https://qwen.invalid/v1"}

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.root = Path(self._dir.name)
        env = {k: v for k, v in os.environ.items()
               if k not in ("DASHSCOPE_API_KEY", "QWEN_BASE_URL", "QWEN_REVIEW_MODEL", "VLM_AUTO_ISSUE_MIN_CONF",
                            "VLM_MAX_REVIEWS_PER_JOB", "DEMO_CITATION_RECIPIENT",
                            "DEMO_SKIP_PLATE_MATCH")}
        env.update(self.ENV)
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        sleeper = mock.patch.object(vr.time, "sleep")
        sleeper.start()
        self.addCleanup(sleeper.stop)
        self.store = Store(self.root / "s.db")
        self.addCleanup(self.store.db.close)
        self.cam = self.store.add_camera("Farmgate 1", "file", "v.mp4", "Farmgate")
        self.n = 0

    def case(self, code="V4", plate_status="read", plate=PLATE, status="pending"):
        """A case with a still, a 20-frame clip and a plate crop on the disk. Returns its id."""
        self.n += 1
        folder = self.root / "evidence" / "gpu" / "job1"
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"{code}_{self.n}_f100"
        cv2.imwrite(str(folder / f"{stem}.jpg"), np.full((90, 160, 3), 60 + self.n, np.uint8))
        cv2.imwrite(str(folder / f"plate_{self.n}.jpg"), np.full((20, 60, 3), 200, np.uint8))
        writer = cv2.VideoWriter(str(folder / f"{stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
        for i in range(20):
            writer.write(np.full((48, 64, 3), i * 10, np.uint8))
        writer.release()
        rel = lambda name: f"evidence/gpu/job1/{name}"          # noqa: E731
        rec = {"code": code, "violation": "Wrong way", "track_id": self.n, "class": "Motorcycle",
               "class_confidence": 0.9, "video_time_s": 12.0, "started_s": 5.0, "wall_time": "2026-10-25 09:30:12",
               "zone": "z", "areas": "", "kph": 0.0, "details": {"majority_heading": "north", "speed_px_s": 40.5}}
        vid = self.store.add_violation(self.cam, None, None, rec, rel(f"{stem}.jpg"), None, rel(f"{stem}.mp4"),
                                       "pending")
        self.store.set_plate(vid, plate_status, "ঢাকা মেট্রো-গ ১২-৩৪৫৬", plate, 0.9,
                             rel(f"plate_{self.n}.jpg") if plate_status in ("read", "partial") else None)
        if status != "pending":
            self.store.review(vid, status, "", by={"user_id": None, "name": "Sgt Rahman"})
        return vid

    def driver(self, email="driver@example.com", **kw):
        return self.store.add_user("driver", "Driver", licence_no=kw.pop("licence_no", None), email=email, **kw)

    def review(self, **over):
        r = vr._blank("qwen3-vl-plus")
        r.update(GOOD)
        r.update(over)
        return r

    def route(self, vid, review=None, **kw):
        return vr.route_case(self.store, vid, self.root, review or self.review(), delivery=None, **kw)


class ParseTests(unittest.TestCase):
    def test_plain_json(self):
        v, c, note, text, ok = vr.parse_reply(json.dumps(GOOD))
        self.assertEqual((v, c, ok), ("violation", 0.93, True))
        self.assertEqual(note, GOOD["police_note"])
        self.assertEqual(text, GOOD["driver_explanation"])

    def test_code_fence_prose_and_think_block(self):
        body = json.dumps(GOOD)
        for text in ("```json\n" + body + "\n```", "```\n" + body + "```",
                     "Here is my answer:\n" + body + "\nHope that helps.",
                     "<think>maybe {not json}</think>" + body):
            self.assertEqual(vr.parse_reply(text)[0], "violation", text[:30])

    def test_unreadable_is_unsure_with_no_confidence(self):
        for text in ("", None, "I think it is a violation", "{broken json", "[1, 2]", '{"verdict": "maybe!"}',
                     '{"confidence": 0.9}'):
            self.assertEqual(vr.parse_reply(text), ("unsure", 0.0, "", "", False), repr(text))

    def test_verdict_spellings(self):
        for raw, want in (("Violation", "violation"), ("not violation", "not_violation"),
                          ("not-a-violation", "not_violation"), ("UNSURE", "unsure"), ("cannot tell", "unsure")):
            self.assertEqual(vr.parse_reply(json.dumps({"verdict": raw, "confidence": 0.5}))[0], want, raw)

    def test_confidence_forms(self):
        for raw, want in ((0.7, 0.7), ("0.7", 0.7), ("85%", 0.85), (85, 0.85), (1, 1.0), (-3, 0.0),
                          ("high", 0.0), (None, 0.0), (250, 1.0), ("nan", 0.0)):
            got = vr.parse_reply(json.dumps({"verdict": "violation", "confidence": raw}))[1]
            self.assertEqual(got, want, raw)

    def test_a_sentence_with_a_digit_never_reaches_the_driver(self):
        said = ("Your vehicle was going the wrong way. It happened at 10:15 on 3 May. "
                "The plate DHAKA 12-3456 was clear. This breaks the one-way rule.")
        text = vr.parse_reply(json.dumps({"verdict": "violation", "confidence": 0.9, "driver_explanation": said}))[3]
        self.assertEqual(text, "Your vehicle was going the wrong way. This breaks the one-way rule.")

    def test_at_most_four_sentences_and_none_for_other_verdicts(self):
        said = " ".join(f"Sentence number {w}." for w in ("one", "two", "three", "four", "five", "six"))
        v = vr.parse_reply(json.dumps({"verdict": "violation", "confidence": 0.9, "driver_explanation": said}))
        self.assertEqual(v[3].count("Sentence"), 4)
        n = vr.parse_reply(json.dumps({"verdict": "not_violation", "confidence": 0.9, "driver_explanation": said}))
        self.assertEqual(n[3], "")


class ReviewCaseTests(Scratch):
    def test_the_request_has_the_pictures_the_facts_and_no_secret_in_the_body(self):
        vid = self.case()
        with mock.patch.object(vr, "_http_post", return_value=reply(GOOD)) as post:
            review = vr.review_case(self.store, vid, self.root)
        url, headers, body, timeout = post.call_args.args
        self.assertEqual(url, "https://qwen.invalid/v1/chat/completions")
        self.assertEqual(headers["Authorization"], "Bearer test-key-not-real")
        self.assertEqual(timeout, 60)
        sent = json.loads(body)
        self.assertEqual(sent["model"], "qwen3-vl-plus")
        content = sent["messages"][0]["content"]
        urls = [p["image_url"]["url"] for p in content if p["type"] == "image_url"]
        self.assertEqual(len(urls), 5)          # still + before / middle / after + plate crop
        self.assertTrue(all(u.startswith("data:image/jpeg;base64,") for u in urls))
        prompt = content[-1]["text"]
        self.assertIn("V4", prompt)
        self.assertIn("majority flow", prompt)
        self.assertIn("Motorcycle", prompt)
        self.assertIn("majority_heading", prompt)
        for private in (PLATE, "2026-10-25", "Farmgate", "test-key-not-real"):
            self.assertNotIn(private, body.decode())
        self.assertEqual(review["verdict"], "violation")
        self.assertEqual(review["tokens"], 1234)
        self.assertEqual(review["model"], "qwen3-vl-plus")
        self.assertEqual(review["error"], "")
        self.assertGreaterEqual(review["latency_s"], 0)

    def test_the_result_is_saved_on_the_case(self):
        vid = self.case()
        with mock.patch.object(vr, "_http_post", return_value=reply(GOOD, fence=True)):
            vr.review_case(self.store, vid, self.root)
        v = self.store.violation(vid)
        self.assertEqual(v["vlm_status"], "done")
        self.assertEqual(v["vlm"]["source"], "qwen_review")
        self.assertEqual(v["vlm"]["verdict"], "violation")
        self.assertEqual(v["vlm"]["confidence"], 0.93)

    def test_large_images_are_scaled_to_1280(self):
        data = vr._scaled_jpeg(np.zeros((2000, 3000, 3), np.uint8))
        import base64
        img = cv2.imdecode(np.frombuffer(base64.b64decode(data.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(max(img.shape[:2]), 1280)

    def test_model_and_threshold_come_from_the_environment(self):
        vid = self.case()
        with mock.patch.dict(os.environ, {"QWEN_REVIEW_MODEL": "qwen-test-model"}):
            with mock.patch.object(vr, "_http_post", return_value=reply(GOOD)) as post:
                review = vr.review_case(self.store, vid, self.root)
        self.assertEqual(json.loads(post.call_args.args[2])["model"], "qwen-test-model")
        self.assertEqual(review["model"], "qwen-test-model")

    def test_missing_key_makes_no_call_and_says_so(self):
        vid = self.case()
        for missing in ("DASHSCOPE_API_KEY", "QWEN_BASE_URL"):
            env = {k: v for k, v in os.environ.items() if k != missing}
            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(vr, "_http_post") as post:
                review = vr.review_case(self.store, vid, self.root)
            post.assert_not_called()
            self.assertEqual((review["verdict"], review["confidence"]), ("unsure", 0.0))
            self.assertIn(missing, review["error"])
            self.assertIn("police officer", review["police_note"])
            self.assertEqual(self.store.violation(vid)["vlm_status"], "failed")

    def test_http_error_is_unsure_with_the_error_and_never_raises(self):
        vid = self.case()
        with mock.patch.object(vr, "_http_post", return_value=(500, "upstream exploded")):
            review = vr.review_case(self.store, vid, self.root)
        self.assertEqual(review["verdict"], "unsure")
        self.assertIn("HTTP 500", review["error"])
        self.assertEqual(self.store.violation(vid)["vlm_status"], "failed")
        with mock.patch.object(vr, "_http_post", return_value=(401, "bad key")):
            self.assertIn("HTTP 401", vr.review_case(self.store, vid, self.root)["error"])

    def test_one_retry_after_a_network_error(self):
        vid = self.case()
        with mock.patch.object(vr, "_http_post", side_effect=[(0, "TimeoutError: slow"), reply(GOOD)]) as post:
            review = vr.review_case(self.store, vid, self.root)
        self.assertEqual(post.call_count, 2)
        self.assertEqual(review["verdict"], "violation")
        with mock.patch.object(vr, "_http_post", return_value=(0, "TimeoutError: slow")) as post:
            review = vr.review_case(self.store, vid, self.root)
        self.assertEqual(post.call_count, 2)        # not a third
        self.assertIn("no answer", review["error"])

    def test_unreadable_reply_is_unsure_with_zero_confidence(self):
        vid = self.case()
        with mock.patch.object(vr, "_http_post", return_value=reply("I cannot decide, sorry")):
            review = vr.review_case(self.store, vid, self.root)
        self.assertEqual((review["verdict"], review["confidence"]), ("unsure", 0.0))
        self.assertIn("could not be read", review["error"])

    def test_a_reply_that_is_not_a_chat_completion(self):
        vid = self.case()
        with mock.patch.object(vr, "_http_post", return_value=(200, "<html>gateway</html>")):
            review = vr.review_case(self.store, vid, self.root)
        self.assertEqual(review["verdict"], "unsure")
        self.assertTrue(review["error"])

    def test_no_pictures_means_no_call(self):
        vid = self.case()
        for p in (self.root / "evidence" / "gpu" / "job1").glob("*"):
            p.unlink()
        with mock.patch.object(vr, "_http_post") as post:
            review = vr.review_case(self.store, vid, self.root)
        post.assert_not_called()
        self.assertEqual(review["verdict"], "unsure")
        self.assertIn("pictures", review["police_note"])

    def test_a_missing_case_and_a_crash_do_not_raise(self):
        self.assertEqual(vr.review_case(self.store, 99999, self.root)["error"], "case not found")
        vid = self.case()
        with mock.patch.object(vr, "evidence_images", side_effect=RuntimeError("disk gone")):
            review = vr.review_case(self.store, vid, self.root)
        self.assertEqual(review["verdict"], "unsure")
        self.assertIn("disk gone", review["error"])

    def test_frames_come_from_the_start_middle_and_end_of_the_clip(self):
        vid = self.case()
        frames = vr.clip_frames(self.root / self.store.violation(vid)["clip"])
        self.assertEqual(len(frames), 3)
        means = [float(f.mean()) for f in frames]
        self.assertEqual(means, sorted(means))
        self.assertEqual(vr.clip_frames(self.root / "nope.mp4"), [])


class GuardTests(Scratch):
    """The driver's explanation claims only what the rule's evidence supports."""

    def kept(self, code, text):
        got, why = vr.guard_explanation(code, text)
        return got == " ".join(text.split()) and why == ""

    def test_a_wrong_way_text_that_stays_on_topic_is_kept(self):
        self.assertTrue(self.kept("V4", GOOD["driver_explanation"]))
        self.assertTrue(self.kept("V4", "Your vehicle was driven against the traffic on its carriageway."))

    def test_a_wrong_way_text_about_lines_indicators_or_turns_is_replaced(self):
        for word in ("lane", "lanes", "line", "lines", "marking", "painted", "indicator", "signal", "signalling",
                     "blinking", "turn", "turned", "U-turn", "crossed", "crossing", "Lane"):
            text = f"Your vehicle was going the wrong way and ignored a {word} on the road."
            got, why = vr.guard_explanation("V4", text)
            self.assertEqual(got, vr.EXPLAIN["V4"]["template"], word)
            self.assertIn("V4 does not cover", why, word)

    def test_each_rule_may_describe_its_own_evidence(self):
        self.assertTrue(self.kept("V5", "Your vehicle drove over a solid white line, which is not allowed."))
        self.assertTrue(self.kept("V5", "Your vehicle crossed a solid painted line into the next lane."))
        self.assertTrue(self.kept("V12", "Your vehicle moved into another lane over a dashed line and its "
                                         "indicator was not flashing."))
        self.assertTrue(self.kept("V13", "Your vehicle made a right turn where a sign forbids turning."))

    def test_each_rule_refuses_the_others_evidence(self):
        for code, text in (("V5", "Your vehicle crossed a solid line without using its indicator."),
                           ("V5", "Your vehicle crossed a dashed line."),
                           ("V5", "Your vehicle was going against the flow of traffic."),
                           ("V12", "Your vehicle crossed a solid line and changed lane."),
                           ("V12", "Your vehicle made a left turn and changed lane."),
                           ("V12", "Your vehicle changed lane while going the wrong way."),
                           ("V13", "Your vehicle changed lane and then turned."),
                           ("V13", "Your vehicle turned without its indicator on."),
                           ("V13", "Your vehicle turned against the flow of traffic.")):
            got, why = vr.guard_explanation(code, text)
            self.assertEqual(got, vr.EXPLAIN[code]["template"], text)
            self.assertTrue(why, text)

    def test_other_rules_and_money_are_never_mentioned(self):
        for text in ("Your vehicle went the wrong way at high speed.", "Your vehicle was also parked badly.",
                     "The rider had no helmet.", "You will have to pay a fine.", "Your licence may be cancelled."):
            self.assertEqual(vr.guard_explanation("V4", text)[0], vr.EXPLAIN["V4"]["template"], text)

    def test_empty_and_over_long_text_use_the_template(self):
        for text in ("", "   ", None):
            got, why = vr.guard_explanation("V5", text)
            self.assertEqual(got, vr.EXPLAIN["V5"]["template"])
            self.assertIn("no usable explanation", why)
        got, why = vr.guard_explanation("V5", "A solid line was crossed " * 40)
        self.assertEqual(got, vr.EXPLAIN["V5"]["template"])
        self.assertIn("too long", why)

    def test_an_unknown_rule_has_no_explanation_at_all(self):
        self.assertEqual(vr.guard_explanation("V9", "Your vehicle did something.")[0], "")

    def test_every_template_passes_its_own_guard_and_names_no_one_else_s_evidence(self):
        for code, spec in vr.EXPLAIN.items():
            self.assertEqual(vr.guard_explanation(code, spec["template"]), (spec["template"], ""), code)
            self.assertFalse([c for c in "0123456789" if c in spec["template"]], code)

    def test_the_case_is_saved_with_the_standard_sentence_and_the_reason(self):
        """The smoke-test failure: a wrong-way case described as 'crossing the lane markings'."""
        vid = self.case()
        wrong = {**GOOD, "driver_explanation": "Your vehicle was travelling against the direction of other "
                 "vehicles. You crossed the lane markings and drove the wrong way, which breaks the rule."}
        with mock.patch.object(vr, "_http_post", return_value=reply(wrong)) as post:
            review = vr.review_case(self.store, vid, self.root)
        self.assertEqual(review["driver_explanation"], vr.EXPLAIN["V4"]["template"])
        self.assertIn("V4 does not cover", review["explanation_note"])
        self.assertEqual(self.store.violation(vid)["vlm"]["driver_explanation"], vr.EXPLAIN["V4"]["template"])
        self.assertEqual(review["verdict"], "violation")        # the verdict itself is untouched
        prompt = json.loads(post.call_args.args[2])["messages"][0]["content"][-1]["text"]
        self.assertIn("may describe ONLY: travelling against the flow of traffic on its side of the road", prompt)

    def test_a_clean_text_is_kept_and_not_flagged(self):
        vid = self.case()
        with mock.patch.object(vr, "_http_post", return_value=reply(GOOD)):
            review = vr.review_case(self.store, vid, self.root)
        self.assertEqual(review["driver_explanation"], GOOD["driver_explanation"])
        self.assertNotIn("explanation_note", review)

    def test_a_not_violation_verdict_gets_no_explanation(self):
        vid = self.case()
        with mock.patch.object(vr, "_http_post", return_value=reply({**GOOD, "verdict": "not_violation"})):
            self.assertEqual(vr.review_case(self.store, vid, self.root)["driver_explanation"], "")


class RoutingTests(Scratch):
    def test_a_confident_violation_with_a_plate_is_confirmed_and_cited(self):
        uid = self.driver("demo@example.com")
        os.environ["DEMO_CITATION_RECIPIENT"] = "demo@example.com"
        vid = self.case()
        self.assertEqual(self.route(vid), "auto_issued")
        v = self.store.violation(vid)
        self.assertEqual(v["status"], "confirmed")
        self.assertIsNone(v["reviewed_by"])
        self.assertEqual(v["reviewed_by_name"], "AI check (qwen3-vl-plus)")
        self.assertIn("Confirmed automatically by the AI check", v["note"])
        c = self.store.citation_by_violation(vid)
        self.assertEqual(c["recipient_user_id"], uid)
        self.assertEqual(c["issued_by_name"], "AI check (qwen3-vl-plus)")
        self.assertIsNone(c["issued_by"])
        self.assertIn(GOOD["driver_explanation"], c["explanation"])
        self.assertEqual(v["vlm"]["route"], "auto_issued")
        self.assertEqual(v["vlm"]["citation_no"], c["citation_no"])
        trail = {(a["action"], a["who"]) for a in self.store.audit_trail("violation", vid)
                 + self.store.audit_trail("citation", c["citation_no"])}
        self.assertIn(("violation.confirmed", "AI check (qwen3-vl-plus)"), trail)
        self.assertIn(("citation.issue", "AI check (qwen3-vl-plus)"), trail)

    def test_the_explanation_facts_come_from_the_record_not_the_model(self):
        self.driver("demo@example.com")
        os.environ["DEMO_CITATION_RECIPIENT"] = "demo@example.com"
        vid = self.case()
        said = ("The motorcycle was on 1 January at 03:00 near Mirpur with plate KHULNA 99-0000. "
                "Your vehicle was driven against the traffic on its side of the road. This breaks the wrong-way rule.")
        raw = vr.parse_reply(json.dumps({"verdict": "violation", "confidence": 0.95, "driver_explanation": said}))
        review = self.review(driver_explanation=raw[3])
        self.assertEqual(self.route(vid, review), "auto_issued")
        text = self.store.citation_by_violation(vid)["explanation"]
        self.assertTrue(text.startswith(f"Vehicle {PLATE} was recorded on 25 October 2026 at 09:30, "
                                        "near Farmgate. "), text)
        for guess in ("1 January", "03:00", "Mirpur", "KHULNA", "99-0000"):
            self.assertNotIn(guess, text)
        self.assertIn("against the traffic", text)

    def test_confidence_threshold(self):
        self.driver("demo@example.com")
        os.environ["DEMO_CITATION_RECIPIENT"] = "demo@example.com"
        low, edge = self.case(), self.case()
        self.assertEqual(self.route(low, self.review(confidence=0.79)), "police")
        self.assertEqual(self.store.violation(low)["status"], "pending")
        self.assertIsNone(self.store.citation_by_violation(low))
        self.assertIn("0.79", self.store.violation(low)["vlm"]["route_reason"])
        self.assertEqual(self.route(edge, self.review(confidence=0.8)), "auto_issued")

    def test_the_threshold_is_configurable(self):
        self.driver("demo@example.com")
        os.environ["DEMO_CITATION_RECIPIENT"] = "demo@example.com"
        vid = self.case()
        with mock.patch.dict(os.environ, {"VLM_AUTO_ISSUE_MIN_CONF": "0.95"}):
            self.assertEqual(self.route(vid, self.review(confidence=0.9)), "police")
        self.assertEqual(self.route(vid, self.review(confidence=0.9)), "auto_issued")

    def test_plate_not_read_goes_to_police(self):
        self.driver("demo@example.com")
        os.environ["DEMO_CITATION_RECIPIENT"] = "demo@example.com"
        for status in ("unreadable", "pending", "partial", ""):
            vid = self.case(plate_status=status, plate="" if status in ("unreadable", "", "pending") else "12-3456")
            self.assertEqual(self.route(vid), "police", status)
            v = self.store.violation(vid)
            self.assertEqual(v["status"], "pending")
            self.assertIn("plate", v["vlm"]["route_reason"])

    def test_a_not_violation_verdict_is_labelled_and_never_dropped(self):
        vid = self.case()
        got = self.route(vid, self.review(verdict="not_violation", confidence=0.99, driver_explanation=""))
        self.assertEqual(got, "police_not_violation")
        v = self.store.violation(vid)
        self.assertEqual(v["status"], "pending")
        self.assertEqual(v["vlm"]["route"], "police_not_violation")
        self.assertIn("not a violation", v["vlm"]["route_reason"])

    def test_unsure_and_error_go_to_police(self):
        self.driver("demo@example.com")
        os.environ["DEMO_CITATION_RECIPIENT"] = "demo@example.com"
        a, b = self.case(), self.case()
        self.assertEqual(self.route(a, self.review(verdict="unsure", confidence=0.95)), "police")
        self.assertEqual(self.route(b, self.review(error="Qwen answered HTTP 500", confidence=0.95)), "police")
        self.assertEqual(self.store.violation(b)["vlm_status"], "failed")
        self.assertEqual(self.store.audit_trail("violation", a), [])

    def test_an_empty_explanation_is_replaced_by_the_standard_sentence(self):
        self.driver("demo@example.com")
        os.environ["DEMO_CITATION_RECIPIENT"] = "demo@example.com"
        vid = self.case()
        self.assertEqual(self.route(vid, self.review(driver_explanation="")), "auto_issued")
        self.assertIn(vr.EXPLAIN["V4"]["template"], self.store.citation_by_violation(vid)["explanation"])

    def test_a_rule_with_no_safe_explanation_goes_to_police(self):
        self.driver("demo@example.com")
        os.environ["DEMO_CITATION_RECIPIENT"] = "demo@example.com"
        vid = self.case(code="V9")
        self.assertEqual(self.route(vid), "police")
        self.assertIn("V9", self.store.violation(vid)["vlm"]["route_reason"])
        self.assertIsNone(self.store.citation_by_violation(vid))

    def test_the_guard_also_runs_at_issue_time(self):
        """Whatever review dict reaches route_case, a wrong-way notice never mentions lines."""
        self.driver("demo@example.com")
        os.environ["DEMO_CITATION_RECIPIENT"] = "demo@example.com"
        vid = self.case()
        bad = "Your vehicle crossed the lane markings and drove the wrong way."
        self.assertEqual(self.route(vid, self.review(driver_explanation=bad)), "auto_issued")
        text = self.store.citation_by_violation(vid)["explanation"]
        self.assertNotIn("lane", text)
        self.assertIn(vr.EXPLAIN["V4"]["template"], text)

    def test_a_case_a_person_already_decided_is_left_alone(self):
        self.driver("demo@example.com")
        os.environ["DEMO_CITATION_RECIPIENT"] = "demo@example.com"
        rejected = self.case(status="rejected")
        self.assertEqual(self.route(rejected), "police")
        self.assertEqual(self.store.violation(rejected)["status"], "rejected")

    def test_a_case_that_cannot_be_cited_is_not_confirmed(self):
        """A missing clip would make the citation refuse; the case must stay pending, not sit confirmed."""
        self.driver("demo@example.com")
        os.environ["DEMO_CITATION_RECIPIENT"] = "demo@example.com"
        vid = self.case()
        (self.root / self.store.violation(vid)["clip"]).unlink()
        self.assertEqual(self.route(vid), "police")
        self.assertEqual(self.store.violation(vid)["status"], "pending")
        self.assertIsNone(self.store.citation_by_violation(vid))

    def test_a_refused_citation_puts_the_case_back(self):
        self.driver("demo@example.com")
        os.environ["DEMO_CITATION_RECIPIENT"] = "demo@example.com"
        vid = self.case()
        with mock.patch.object(cit, "issue", side_effect=cit.Refused("clip changed")):
            self.assertEqual(self.route(vid), "police")
        v = self.store.violation(vid)
        self.assertEqual((v["status"], v["reviewed_by_name"]), ("pending", ""))
        self.assertIn("clip changed", v["vlm"]["route_reason"])

    def test_advisory_codes_are_never_auto_cited(self):
        self.driver("demo@example.com")
        os.environ["DEMO_CITATION_RECIPIENT"] = "demo@example.com"
        vid = self.case(code="V2")
        self.assertEqual(self.route(vid), "police")
        self.assertIsNone(self.store.citation_by_violation(vid))


class RecipientTests(Scratch):
    def test_the_registered_owner_gets_it_before_the_demo_account(self):
        demo = self.driver("demo@example.com")
        owner = self.driver("owner@example.com")
        os.environ["DEMO_CITATION_RECIPIENT"] = "demo@example.com"
        registry.ensure_schema(self.store)
        registry.save(self.store, {"name": "Admin"}, {"plate": PLATE, "owner_name": "Owner", "email": "owner@example.com"})
        self.assertEqual(vr.resolve_recipient(self.store, PLATE), (owner, ""))
        vid = self.case()
        self.assertEqual(self.route(vid), "auto_issued")
        self.assertEqual(self.store.citation_by_violation(vid)["recipient_user_id"], owner)
        self.assertNotEqual(owner, demo)

    def test_the_owner_is_found_by_licence_number_too(self):
        owner = self.driver("", licence_no="DL123456")
        registry.ensure_schema(self.store)
        registry.save(self.store, {"name": "Admin"}, {"plate": PLATE, "licence_no": "DL-123456"})
        self.assertEqual(vr.resolve_recipient(self.store, PLATE)[0], owner)

    def test_no_owner_falls_back_to_the_demo_recipient(self):
        demo = self.driver("demo@example.com")
        os.environ["DEMO_CITATION_RECIPIENT"] = "  Demo@Example.com "
        self.assertEqual(vr.resolve_recipient(self.store, PLATE), (demo, ""))
        # an owner with no account of their own also falls back
        registry.save(self.store, {"name": "Admin"}, {"plate": PLATE, "email": "nobody@example.com"})
        self.assertEqual(vr.resolve_recipient(self.store, PLATE)[0], demo)

    def test_demo_mode_skips_the_registry_and_the_plate(self):
        """DEMO_SKIP_PLATE_MATCH=1: the test driver gets every confident citation, read plate or not, owner or not."""
        owner = self.driver("owner@example.com")
        registry.ensure_schema(self.store)
        registry.save(self.store, {"name": "Admin"}, {"plate": PLATE, "owner_name": "Owner", "email": "owner@example.com"})
        os.environ.update(DEMO_CITATION_RECIPIENT="Tester@Example.com", DEMO_SKIP_PLATE_MATCH="1")
        self.assertIsNone(self.store.user_by_email("tester@example.com"))
        read, unread = self.case(), self.case(plate_status="unreadable", plate="")
        self.assertEqual(self.route(read), "auto_issued")
        self.assertEqual(self.route(unread), "auto_issued")
        tester = self.store.user_by_email("tester@example.com")      # created on first use, as a driver
        self.assertEqual((tester["role"], tester["active"]), ("driver", 1))
        for vid in (read, unread):
            self.assertEqual(self.store.citation_by_violation(vid)["recipient_user_id"], tester["id"])
        self.assertNotEqual(tester["id"], owner)

    def test_demo_mode_keeps_the_confidence_gate(self):
        os.environ.update(DEMO_CITATION_RECIPIENT="tester@example.com", DEMO_SKIP_PLATE_MATCH="1")
        vid = self.case(plate_status="unreadable", plate="")
        self.assertEqual(self.route(vid, self.review(confidence=0.5)), "police")
        self.assertIsNone(self.store.citation_by_violation(vid))
        self.assertEqual(self.route(vid, self.review(verdict="unsure", confidence=0.95)), "police")

    def test_demo_mode_never_addresses_a_staff_or_disabled_account(self):
        os.environ.update(DEMO_CITATION_RECIPIENT="cop@example.com", DEMO_SKIP_PLATE_MATCH="1")
        self.store.add_user("controller", "Cop", email="cop@example.com")
        vid = self.case(plate_status="unreadable", plate="")
        self.assertEqual(self.route(vid), "police")
        self.assertIn("staff account", self.store.violation(vid)["vlm"]["route_reason"])
        os.environ["DEMO_CITATION_RECIPIENT"] = "gone@example.com"
        self.store.update_user(self.driver("gone@example.com"), active=0)
        self.assertEqual(self.route(vid), "police")
        self.assertIn("disabled", self.store.violation(vid)["vlm"]["route_reason"])

    def test_nobody_to_send_it_to_leaves_the_case_for_police(self):
        vid = self.case()
        self.assertIsNone(vr.resolve_recipient(self.store, PLATE)[0])
        self.assertEqual(self.route(vid), "police")
        v = self.store.violation(vid)
        self.assertEqual(v["status"], "pending")
        self.assertIn("No driver account", v["vlm"]["route_reason"])
        os.environ["DEMO_CITATION_RECIPIENT"] = "ghost@example.com"      # no such account
        self.assertIsNone(vr.resolve_recipient(self.store, PLATE)[0])

    def test_a_disabled_account_is_not_a_recipient(self):
        uid = self.driver("demo@example.com")
        self.store.x("UPDATE users SET active=0 WHERE id=?", (uid,))
        os.environ["DEMO_CITATION_RECIPIENT"] = "demo@example.com"
        self.assertIsNone(vr.resolve_recipient(self.store, PLATE)[0])


class ReviewJobTests(Scratch):
    def setUp(self):
        super().setUp()
        self.driver("demo@example.com")
        os.environ["DEMO_CITATION_RECIPIENT"] = "demo@example.com"

    def test_counts_per_route_and_progress(self):
        ids = [self.case(), self.case(), self.case(plate_status="unreadable", plate=""), self.case()]
        answers = [reply(GOOD),
                   reply({**GOOD, "verdict": "not_violation", "confidence": 0.9}),
                   reply(GOOD),
                   reply({**GOOD, "confidence": 0.4})]
        seen = []
        with mock.patch.object(vr, "_http_post", side_effect=answers) as post:
            counts = vr.review_job(self.store, ids, self.root, progress=seen.append, delivery=None)
        self.assertEqual(post.call_count, 4)
        self.assertEqual(counts, {"auto_issued": 1, "police": 2, "police_not_violation": 1, "reviewed": 4,
                                  "over_budget": 0, "skipped": 0, "total": 4})
        self.assertEqual(seen, ["AI check 1/4", "AI check 2/4", "AI check 3/4", "AI check 4/4"])

    def test_the_budget_caps_qwen_calls_and_the_rest_go_to_police_with_a_note(self):
        ids = [self.case() for _ in range(5)]
        os.environ["VLM_MAX_REVIEWS_PER_JOB"] = "2"
        with mock.patch.object(vr, "_http_post", return_value=reply(GOOD)) as post:
            counts = vr.review_job(self.store, ids, self.root, delivery=None)
        self.assertEqual(post.call_count, 2)
        self.assertEqual((counts["auto_issued"], counts["police"], counts["over_budget"], counts["reviewed"]),
                         (2, 3, 3, 2))
        late = self.store.violation(ids[-1])
        self.assertEqual(late["status"], "pending")
        self.assertIn("limit of 2 AI checks", late["vlm"]["police_note"])
        self.assertEqual(late["vlm"]["verdict"], "unsure")

    def test_the_default_budget_is_eighty(self):
        self.assertEqual(vr.max_reviews(), 80)
        self.assertEqual(vr.min_confidence(), 0.8)
        os.environ["VLM_MAX_REVIEWS_PER_JOB"] = "banana"
        self.assertEqual(vr.max_reviews(), 80)

    def test_without_a_key_every_case_goes_to_police(self):
        ids = [self.case() for _ in range(3)]
        env = {k: v for k, v in os.environ.items() if k != "DASHSCOPE_API_KEY"}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(vr, "_http_post") as post:
            counts = vr.review_job(self.store, ids, self.root, delivery=None)
        post.assert_not_called()
        self.assertEqual((counts["police"], counts["auto_issued"]), (3, 0))
        v = self.store.violation(ids[0])
        self.assertEqual(v["status"], "pending")
        self.assertIn("DASHSCOPE_API_KEY", v["vlm"]["route_reason"])

    def test_decided_and_missing_cases_are_skipped(self):
        done = self.case(status="confirmed")
        with mock.patch.object(vr, "_http_post") as post:
            counts = vr.review_job(self.store, [done, 424242], self.root, delivery=None)
        post.assert_not_called()
        self.assertEqual(counts["skipped"], 2)

    def test_a_broken_progress_callback_does_not_stop_the_job(self):
        ids = [self.case()]
        with mock.patch.object(vr, "_http_post", return_value=reply(GOOD)):
            counts = vr.review_job(self.store, ids, self.root, progress=lambda _: 1 / 0, delivery=None)
        self.assertEqual(counts["auto_issued"], 1)

    def test_the_default_delivery_video_maker_is_the_standard_one(self):
        ids = [self.case()]
        with mock.patch.object(vr, "_http_post", return_value=reply(GOOD)), \
                mock.patch("surveillance.clips.make_delivery_clip") as maker:
            vr.review_job(self.store, ids, self.root)
        maker.assert_called_once()



class HelmetTestCases(unittest.TestCase):
    def test_a_helmet_case_is_never_issued_automatically(self):
        self.assertNotIn("V6", vr.EXPLAIN)                   # no driver explanation, so it goes to the police
        self.assertEqual(vr.guard_explanation("V6", "The rider has no helmet on.")[0], "")
        self.assertIn("V6", vr.RULES)                        # but the AI check still knows what to look for


if __name__ == "__main__":
    unittest.main()
