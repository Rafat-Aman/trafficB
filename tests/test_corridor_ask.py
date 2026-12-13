"""Corridor mode of the Ask page (surveillance/corridor_ask.py), its HTTP endpoints, the Qwen client and the
bus-stand helpers, on a SYNTHETIC corridor: six vehicles and five bus-stand stops written here, not the 11 Dec
recordings. Qwen is never called: tests replace qwen_chat._post.
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI  # noqa: E402

from surveillance import api_query  # noqa: E402
from surveillance import corridor_ask as CA  # noqa: E402
from surveillance import qwen_chat as Q  # noqa: E402
from surveillance.corridor import busstop as BS  # noqa: E402
from surveillance.store import Store  # noqa: E402
from tests.test_citation import asgi_call  # noqa: E402
from tests.test_map import FakeAuth  # noqa: E402

START = "2026-12-11T12:25:05+06:00"           # timeline second 0; 12:30:00 is second 295, 12:40:00 is 895
STAND = {"id": "kurmitola", "camera": "kurmitola", "name": "Kurmitola bus stand", "along": [5.0, 60.0],
         "kerb_d": -12.2, "bay_line_d": -8.7, "lane_lines_d": [-3.5, 0.0, 3.55],
         "recordings": [{"stem": "M1", "t0": 0.0, "t1": 1300.0}],
         "rules": {"standing_ms": 1.0, "bus_min_s": 5.0, "other_min_s": 10.0, "parked_s": 60.0}}


def sighting(cam, stem, t0, kmh, stand_s=0, lane="", plate=None, tid=1):
    s = {"cam": cam, "stem": stem, "tids": [tid], "t0": t0, "t1": t0 + 4, "kmh": kmh, "kmh_min": kmh, "stand_s": stand_s,
         "d": 0.0, "lane": lane, "crop": f"thumbs/{stem}/{tid}_0.jpg"}
    if plate:
        s.update(plate=plate, plate_conf=0.8)
    return s


def vehicle(vid, cls, colour, sightings, journey=None, plate=None):
    v = {"id": vid, "cls": cls, "colour": colour, "seen": [s["cam"] for s in sightings],
         "t0": sightings[0]["t0"], "t1": sightings[-1]["t1"], "sightings": sightings, "journey": journey or {}}
    if plate:
        v.update(plate=plate, plate_digits="".join(ch for ch in plate if ch.isdigit()), plate_conf=0.8)
    return v


def event(eid, kind, cls, tid, t0, t1, lane, **kw):
    e = {"id": eid, "kind": kind, "stand": "kurmitola", "camera": "kurmitola", "stem": "M1", "tid": tid, "tids": [tid],
         "cls": cls, "colour": kw.pop("colour", ""), "t0": t0, "t1": t1, "seconds": round(t1 - t0, 1),
         "parked": kind == "standing_in_bay" and t1 - t0 >= 60, "lane": lane, "lane_name": BS.lane_name(lane),
         "crops": [], "picture": f"ask/busstop/{eid}.jpg", "text": f"{cls} {kind} {eid}"}
    e.update(kw)
    return e


def minutes(n_rows, slow=None):
    rows = []
    for k in range(n_rows):
        t0 = 55 + 60 * k                       # 12:26:00 is timeline second 55
        rows.append({"m": k, "t0": t0, "n": 60 if k == slow else 40, "by_class": {"Car": 20, "Bus": 5},
                     "kmh": 20.0 if k == slow else 40.0, "standing": 6 if k == slow else 0, "covered_s": 60.0})
    return rows


def build_facts(view: Path):
    """facts.json, the pictures it names (a few bytes each: nothing here decodes them) and nothing else."""
    vehicles = [
        vehicle(1, "Car", "grey", [sighting("kuril", "K1", 100, 71, plate="DHAKA METRO-GHA 22-5589", tid=11),
                                   sighting("shewra", "S1", 140, 59, lane="1 of 4", tid=12),
                                   sighting("kurmitola", "M1", 165, 52, tid=13)],
                {"kuril->shewra": {"travel_s": 40.0, "dist_m": 440.0, "kmh": 39.6},
                 "shewra->kurmitola": {"travel_s": 25.0, "dist_m": 330.0, "kmh": 47.5}},
                plate="DHAKA METRO-GHA 22-5589"),
        vehicle(2, "Bus", "white", [sighting("kuril", "K1", 320, 30, tid=21)]),
        vehicle(3, "Bus", "green", [sighting("kuril", "K1", 400, 22, stand_s=6, tid=31),
                                    sighting("kurmitola", "M1", 470, 5, stand_s=20, tid=32)],
                {"kuril->kurmitola": {"travel_s": 70.0, "dist_m": 920.0, "kmh": 47.3}}),
        vehicle(4, "Motorbike", "black", [sighting("kuril", "K1", 200, 80, tid=41), sighting("shewra", "S1", 225, 75, tid=42)],
                {"kuril->shewra": {"travel_s": 25.0, "dist_m": 553.0, "kmh": 79.6}}),
        vehicle(5, "CNG", "green", [sighting("kurmitola", "M1", 700, 15, stand_s=12, tid=51)]),
        vehicle(6, "Car", "white", [sighting("kuril", "K1", 500, 50, tid=61), sighting("shewra", "S1", 540, 48, tid=62),
                                    sighting("kurmitola", "M1", 565, 45, tid=63)],
                {"kuril->shewra": {"travel_s": 40.0, "dist_m": 440.0, "kmh": 39.6},
                 "shewra->kurmitola": {"travel_s": 25.0, "dist_m": 330.0, "kmh": 47.5}}),
    ]
    events = [
        event("bs1", "bus_outside_bay", "Bus", 32, 470.0, 490.0, 1, colour="green", vehicle_id=3, bay_held_by=["bs2"]),
        event("bs2", "standing_in_bay", "Car", 70, 400.0, 480.0, 0, colour="white", buses_outside_meanwhile=["bs1"]),
        event("bs3", "standing_in_bay", "Motorbike", 71, 820.0, 845.0, 0),
        event("bs4", "standing_in_bay", "Motorbike", 71, 900.0, 915.0, 0),          # the same motorbike again
        event("bs5", "bus_in_bay", "Bus", 72, 850.0, 870.0, 0),
    ]
    frames = {"K1": {"every": 5.0, "t": list(range(0, 600, 5))}, "S1": {"every": 5.0, "t": list(range(0, 600, 5))},
              "M1": {"every": 5.0, "t": list(range(0, 1300, 5))}}
    facts = {"version": 1, "site": "test", "title": "Test corridor", "timeline_start": START, "duration": 1361.26,
             "road": "Test Road",
             "cameras": [{"id": "kuril", "name": "Kuril", "recordings": [{"stem": "K1", "t0": 0.0, "t1": 600.0}]},
                         {"id": "shewra", "name": "Shewra", "recordings": [{"stem": "S1", "t0": 0.0, "t1": 600.0}]},
                         {"id": "kurmitola", "name": "Kurmitola", "recordings": [{"stem": "M1", "t0": 0.0, "t1": 1300.0}]}],
             "vehicles": vehicles,
             "minutes": {"kuril": minutes(9), "shewra": minutes(9), "kurmitola": minutes(21, slow=13)},
             "counts": {"vehicles": len(vehicles), "plates": 1},
             "frames": frames,
             "busstop": {"stands": [STAND], "events": events,
                         "summary": {"bus_outside_bay": 1, "standing_in_bay": 3, "bus_in_bay": 1}}}
    (view / "ask").mkdir(parents=True, exist_ok=True)
    (view / "ask" / "facts.json").write_text(json.dumps(facts))
    for stem, f in frames.items():
        d = view / "ask" / "frames" / stem
        d.mkdir(parents=True, exist_ok=True)
        for t in f["t"]:
            (d / f"{t:05d}.jpg").write_bytes(b"\xff\xd8 frame")
    (view / "ask" / "busstop").mkdir(exist_ok=True)
    for e in events:
        (view / e["picture"]).write_bytes(b"\xff\xd8 stand")
    for v in vehicles:
        for s in v["sightings"]:
            (view / s["crop"]).parent.mkdir(parents=True, exist_ok=True)
            (view / s["crop"]).write_bytes(b"\xff\xd8 crop")
    return facts


def completion(content, tin=100, tout=20):
    return 200, json.dumps({"choices": [{"message": {"content": content}}],
                            "usage": {"prompt_tokens": tin, "completion_tokens": tout}})


class FakeQwen:
    """Stands in for qwen_chat._post: answers the planning prompt with `plan`, the looking prompt with `look`."""

    def __init__(self, plan=None, look=None, plan_status=200):
        self.plan, self.look, self.plan_status, self.calls = plan, look, plan_status, []

    def __call__(self, url, headers, body, timeout):
        msg = json.loads(body)
        self.calls.append(msg)
        system = msg["messages"][0]["content"]
        if system.startswith("You turn a question"):
            if self.plan_status != 200:
                return self.plan_status, '{"error": {"message": "server busy"}}'
            return completion(json.dumps(self.plan))
        return completion(json.dumps(self.look), tin=3000, tout=120)


QWEN_ENV = {"DASHSCOPE_API_KEY": "test-key", "QWEN_BASE_URL": "https://qwen.test/compatible-mode/v1"}


class Scratch(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.data = Path(self._dir.name)
        self.view, self.extra = CA.dirs(self.data)
        build_facts(self.view)
        self.c = CA.load(self.view, self.extra)
        env = mock.patch.dict(os.environ, {k: "" for k in QWEN_ENV})      # Qwen off unless a test turns it on
        env.start()
        self.addCleanup(env.stop)

    def qwen(self, fake):
        p1 = mock.patch.dict(os.environ, QWEN_ENV)
        p2 = mock.patch.object(Q, "_post", fake)
        p1.start(), p2.start()
        self.addCleanup(p1.stop)
        self.addCleanup(p2.stop)
        return fake


class ValidateTests(Scratch):
    def test_values_the_question_does_not_contain_are_dropped(self):
        q = "How many buses passed Kuril between 12:30 and 12:40?"
        plan, dropped = CA.validate({"task": "count", "classes": ["Bus", "Spaceship"], "cameras": ["kuril", "shewra"],
                                     "t_from": "12:30", "t_to": "12:40", "plate": "11-2233", "min_kmh": 40,
                                     "vehicle_id": 12}, self.c, q)
        self.assertEqual(plan["task"], "count")
        self.assertEqual(plan["classes"], ["Bus"])
        self.assertEqual(plan["cameras"], ["kuril"])
        self.assertEqual((plan["t_from"], plan["t_to"]), (295.0, 895.0))
        for k in ("plate", "min_kmh", "vehicle_id"):      # 40 and 12 occur only inside the times 12:30 and 12:40
            self.assertNotIn(k, plan)
        text = " | ".join(dropped)
        for bit in ("Spaceship", "Shewra", "11-2233", "40", "12"):
            self.assertIn(bit, text)

    def test_values_the_question_contains_are_kept(self):
        plan, dropped = CA.validate({"task": "vehicle", "plate": "22-5589", "classes": ["car"]}, self.c,
                                    "Where was car 22-5589 seen?")
        self.assertEqual((plan["plate"], plan["classes"]), ("22-5589", ["Car"]))
        plan, _ = CA.validate({"task": "list", "min_kmh": 60, "from_camera": "kuril", "to_camera": "shewra"}, self.c,
                              "Which vehicles went over 60 km/h between Kuril and Shewra?")
        self.assertEqual((plan["min_kmh"], plan["from_camera"], plan["to_camera"]), (60.0, "kuril", "shewra"))
        plan, _ = CA.validate({"task": "look", "vehicle_id": 3}, self.c, "What does vehicle DV-000003 look like?")
        self.assertEqual(plan["vehicle_id"], 3)

    def test_a_time_the_question_does_not_state_is_dropped(self):
        plan, dropped = CA.validate({"task": "count", "t_from": "12:30", "t_to": "12:40"}, self.c, "How many buses?")
        self.assertNotIn("t_from", plan)
        self.assertTrue(any("time" in d for d in dropped))

    def test_a_trip_against_the_traffic_is_turned_round(self):
        plan, _ = CA.validate({"task": "journey", "from_camera": "kurmitola", "to_camera": "kuril"}, self.c,
                              "How long from Kurmitola to Kuril?")
        self.assertEqual((plan["from_camera"], plan["to_camera"], plan["reversed"]), ("kuril", "kurmitola", True))

    def test_an_edited_plan_is_checked_against_the_data_but_not_the_question(self):
        plan, dropped = CA.validate({"task": "count", "cameras": ["shewra", "nowhere"], "plate": "5589", "min_kmh": 45,
                                     "t_from": "12:30", "t_to": "12:40", "classes": ["Bus"]}, self.c, "buses", grounded=False)
        self.assertEqual(plan["cameras"], ["shewra"])
        self.assertEqual((plan["plate"], plan["min_kmh"], plan["t_from"]), ("5589", 45.0, 295.0))
        self.assertTrue(any("nowhere" in d for d in dropped))

    def test_the_bus_bay_is_a_place_not_a_vehicle_class(self):
        plan, _ = CA.validate({"task": "busstop", "busstop_kind": "standing_in_bay", "classes": ["Bus"]}, self.c,
                              "Which vehicles were parked in the bus bay?")
        self.assertNotIn("classes", plan)


class AnswerTests(Scratch):
    def ask(self, q, **kw):
        return CA.answer(self.c, q, use_qwen=kw.pop("use_qwen", False), **kw)

    def test_count_comes_from_the_facts_with_the_recording_gap_said(self):
        r = self.ask("How many buses passed Kuril between 12:30 and 12:40?")
        self.assertEqual((r["plan_source"], r["plan"]["task"]), ("rules", "count"))
        self.assertEqual(r["answer"]["value"], 2)
        self.assertIn("2 buses passed Kuril", r["answer"]["text"])
        self.assertTrue(any("Kuril recorded" in n for n in r["notes"]))       # Kuril stopped recording at 12:35:05
        self.assertEqual({v["id"] for v in r["vehicles"]}, {2, 3})
        self.assertTrue(r["vehicles"][0]["link"].startswith("/corridor?select="))
        self.assertEqual(r["times"], {"from": "12:30:00", "to": "12:40:00"})

    def test_a_time_outside_the_recordings_gets_no_number(self):
        r = self.ask("How many buses passed Kuril between 5 and 6 pm?")
        self.assertEqual(r["answer"]["mode"], "insufficient")
        self.assertIn("Nothing was recorded then", r["answer"]["text"])
        self.assertNotIn("value", r["answer"])

    def test_trip_speeds(self):
        r = self.ask("Which vehicles went over 60 km/h between Kuril and Shewra?")
        self.assertEqual(r["answer"]["value"], 1)
        self.assertEqual([v["id"] for v in r["vehicles"]], [4])
        self.assertIn(CA.CAVEAT_REID, r["caveats"])

    def test_the_text_counts_the_cards_shown(self):
        r = CA.answer(self.c, "List vehicles", use_qwen=False, plan_override={"task": "list", "limit": 2, "sort": "fastest"})
        self.assertEqual(len(r["vehicles"]), 2)
        self.assertTrue(r["answer"]["text"].endswith("; the 2 fastest are shown."), r["answer"]["text"])
        r = CA.answer(self.c, "List vehicles", use_qwen=False, plan_override={"task": "list", "limit": 1})
        self.assertTrue(r["answer"]["text"].endswith("; the first in time is shown."), r["answer"]["text"])

    def test_journey_joins_legs_and_direct_trips(self):
        r = self.ask("How long does it take from Kuril to Kurmitola?")
        self.assertEqual(r["plan"]["task"], "journey")
        self.assertEqual(r["answer"]["value"], 3)                 # vehicles 1 and 6 by two legs, 3 directly
        self.assertEqual(r["answer"]["stats"]["travel_s"]["median"], 65.0)

    def test_one_vehicle_by_its_plate(self):
        r = self.ask("Where was car 22-5589 seen?")
        self.assertEqual((r["plan"]["task"], r["answer"]["value"]), ("vehicle", 1))
        self.assertIn("Kuril at 12:26:45", r["answer"]["text"])
        self.assertIn("lane 1 of 4", r["answer"]["text"])
        self.assertIn(CA.CAVEAT_PLATE, r["caveats"])

    def test_buses_outside_the_bay(self):
        r = self.ask("Which buses did not stop in the bus bay at Kurmitola?")
        self.assertEqual((r["plan"]["task"], r["plan"]["busstop_kind"]), ("busstop", "bus_outside_bay"))
        self.assertIn("1 bus stopped in a running lane instead of the bus bay (1 stop, 20 s)", r["answer"]["text"])
        self.assertIn("During that stop the bay was occupied", r["answer"]["text"])
        ev = r["events"]
        self.assertEqual([e["id"] for e in ev], ["bs1"])
        self.assertTrue(ev[0]["violation"])
        self.assertEqual(ev[0]["bay_held_by"][0]["cls"], "Car")              # expanded for the page
        self.assertIn("select=3", ev[0]["link"])
        self.assertIn(CA.CAVEAT_BUSSTOP, r["caveats"])

    def test_vehicles_parked_in_the_bay_are_counted_once_each(self):
        r = self.ask("Which vehicles were parked in the bus bay?")
        self.assertEqual(r["plan"]["busstop_kind"], "standing_in_bay")
        self.assertNotIn("classes", r["plan"])
        text = r["answer"]["text"]
        self.assertIn("2 other vehicles stood in the bus bay", text)            # the motorbike stood there twice
        self.assertIn("1 of them over a minute", text)
        self.assertEqual(r["events"][0]["id"], "bs2")                           # the longest first
        self.assertIn("kerb", r["answer"]["rule"]["bay"])

    def test_a_bus_in_the_second_lane_is_a_bus_stand_question(self):
        r = self.ask("Which buses stopped in the second lane at Kurmitola?")
        self.assertEqual((r["plan"]["task"], r["plan"]["busstop_kind"]), ("busstop", "bus_outside_bay"))
        self.assertEqual([e["id"] for e in r["events"]], ["bs1"])

    def test_how_long_they_stood(self):
        r = self.ask("Which vehicles were parked in the bus bay for more than 1 minute?")
        self.assertEqual((r["plan"]["busstop_kind"], r["plan"]["min_seconds"]), ("standing_in_bay", 60.0))
        self.assertEqual([e["id"] for e in r["events"]], ["bs2"])
        self.assertIn("1 other vehicle stood in the bus bay for 60 s or more", r["answer"]["text"])
        self.assertNotIn("over a minute", r["answer"]["text"])
        r = self.ask("Which vehicles blocked the bus bay for more than 20 seconds?")
        self.assertEqual({e["id"] for e in r["events"]}, {"bs2", "bs3"})                 # bs4 stood 15 s
        r = self.ask("Which CNGs stopped at Kurmitola for more than 10 seconds?")
        self.assertEqual((r["plan"]["task"], [v["id"] for v in r["vehicles"]]), ("list", [5]))
        plan, dropped = CA.validate({"task": "busstop", "min_seconds": 45}, self.c, "Which vehicles were parked in the bay?")
        self.assertNotIn("min_seconds", plan)
        self.assertTrue(any("45" in d for d in dropped))
        plan, _ = CA.validate({"task": "busstop", "min_seconds": 120}, self.c, "parked for over 2 minutes?")
        self.assertEqual(plan["min_seconds"], 120.0)

    def test_average_speed_at_a_camera(self):
        r = self.ask("What is the average speed at Kuril?")
        self.assertEqual(r["plan"]["task"], "traffic")
        self.assertIn("Kuril: median speed 50 km/h over 5 vehicles", r["answer"]["text"])
        r = self.ask("What is the average speed of cars between Kuril and Shewra?")
        self.assertEqual((r["plan"]["task"], r["answer"]["value"]), ("journey", 2))

    def test_why_without_qwen_gives_the_measurements_and_says_no_picture_was_seen(self):
        r = self.ask("Why did traffic slow down at Kurmitola around 12:39?")
        self.assertEqual(r["plan"]["task"], "why")
        self.assertIn("fell to 20 km/h at 12:39", r["answer"]["text"])
        self.assertEqual(r["look"]["mode"], "unavailable")
        self.assertEqual(r["calls"], [])


class QwenTests(Scratch):
    def test_qwen_plans_and_invented_values_are_dropped(self):
        fake = self.qwen(FakeQwen(plan={"task": "count", "classes": ["Bus"], "cameras": ["kuril"], "t_from": "12:30",
                                        "t_to": "12:40", "plate": "11-2233"}))
        r = CA.answer(self.c, "How many buses passed Kuril between 12:30 and 12:40?")
        self.assertEqual(r["plan_source"], "qwen")
        self.assertEqual(r["answer"]["value"], 2)
        self.assertNotIn("plate", r["plan"])
        self.assertTrue(any("11-2233" in d for d in r["dropped"]))
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(fake.calls[0]["model"], Q.model_name())
        self.assertEqual(r["tokens"], 120)

    def test_a_failed_plan_falls_back_to_the_rules(self):
        self.qwen(FakeQwen(plan_status=503))
        r = CA.answer(self.c, "How many buses passed Kuril between 12:30 and 12:40?")
        self.assertEqual((r["plan_source"], r["answer"]["value"]), ("rules", 2))
        self.assertTrue(any("Qwen could not read the question" in n for n in r["notes"]))

    def test_why_sends_a_few_stored_pictures_and_keeps_only_real_citations(self):
        fake = self.qwen(FakeQwen(plan={"task": "why", "cameras": ["kurmitola"], "t_from": "12:37", "t_to": "12:41"},
                                  look={"answer": "Buses stopped in the running lane while the bay was occupied.",
                                        "sufficient": True, "confidence": 0.7, "cites": ["P1", "P99"],
                                        "limits": "Pictures are 5 s apart."}))
        r = CA.answer(self.c, "Why did traffic slow down at Kurmitola around 12:39?")
        look = r["look"]
        self.assertEqual(look["mode"], "ai")
        self.assertEqual(look["cites"], ["P1"])                       # P99 was never shown
        self.assertLessEqual(len(look["pictures"]), CA.MAX_PICTURES)
        self.assertTrue(look["pictures"][0]["url"].startswith("ask/busstop/"))   # bus-stand evidence first
        sent = fake.calls[1]["messages"][1]["content"]
        self.assertEqual(sum(1 for part in sent if part["type"] == "image_url"), len(look["pictures"]))
        self.assertIn("fell to 20 km/h", r["answer"]["text"])        # the measured part stays the program's
        self.assertEqual([x["step"] for x in r["calls"]], ["plan", "look"])

    def test_an_answer_citing_nothing_is_not_shown_as_a_finding(self):
        self.qwen(FakeQwen(plan={"task": "why", "cameras": ["kurmitola"], "t_from": "12:37", "t_to": "12:41"},
                           look={"answer": "A crash blocked the road.", "sufficient": True, "confidence": 0.9, "cites": []}))
        r = CA.answer(self.c, "Why did traffic slow down at Kurmitola around 12:39?")
        self.assertEqual(r["look"]["mode"], "insufficient")
        self.assertIn("cited none", r["look"]["text"])

    def test_insufficient_pictures_are_said(self):
        self.qwen(FakeQwen(plan={"task": "why", "cameras": ["kurmitola"], "t_from": "12:37", "t_to": "12:41"},
                           look={"answer": "The pictures do not show a cause.", "sufficient": False, "cites": ["P1"]}))
        r = CA.answer(self.c, "Why did traffic slow down at Kurmitola around 12:39?")
        self.assertEqual(r["look"]["mode"], "insufficient")

    def test_the_client_never_raises_and_reads_fenced_json(self):
        with mock.patch.dict(os.environ, {k: "" for k in QWEN_ENV}):
            self.assertIn("not set up", Q.chat([{"role": "user", "content": "hi"}])["error"])
        self.assertEqual(Q.json_object('<think>x</think>```json\n{"a": 1}\n```'), {"a": 1})
        self.assertIsNone(Q.json_object("no json here"))
        with mock.patch.dict(os.environ, QWEN_ENV), mock.patch.object(Q, "_post", lambda *a: (0, "timeout")), \
                mock.patch.object(Q.time, "sleep", lambda s: None):
            self.assertIn("no answer from Qwen", Q.chat([{"role": "user", "content": "hi"}])["error"])


class DescribeTests(Scratch):
    def reply(self, entries):
        def post(url, headers, body, timeout):
            self.sent = json.loads(body)
            return completion(json.dumps({"vehicles": entries}), tin=900, tout=400)
        return post

    def test_labels_and_classes_must_match_what_was_sent(self):
        vs = [self.c.by_id[1], self.c.by_id[2], self.c.by_id[3]]          # Car, Bus, Bus
        entries = [{"id": "V1", "detector": "Car", "type": "sedan car", "summary": "grey sedan"},
                   {"id": "V2", "detector": "Car", "type": "city bus", "summary": "shifted: V2 was sent as a Bus"},
                   {"id": 3, "detector": "Bus", "type": "city bus", "summary": "numbered, not labelled"},
                   {"id": "V9", "detector": "Bus", "summary": "no such label"}]
        self.qwen(self.reply(entries))
        got, info = CA.describe_batch(self.c, vs)
        self.assertEqual(list(got), [1])
        self.assertEqual(got[1]["summary"], "grey sedan")
        self.assertEqual(len(got[1]["crops"]), 2)                       # two of its three crops, largest first
        self.assertTrue(set(got[1]["crops"]) <= {s["crop"] for s in self.c.by_id[1]["sightings"]})
        self.assertEqual(info["mismatched"], 3)
        labels = [p["text"] for p in self.sent["messages"][0]["content"] if p["type"] == "text"][1:]
        self.assertEqual(labels, ["V1 (detector: Car):", "V2 (detector: Bus):", "V3 (detector: Bus):"])

    def test_describe_all_is_resumable_and_searchable(self):
        def post(url, headers, body, timeout):
            texts = [p["text"] for p in json.loads(body)["messages"][0]["content"] if p["type"] == "text"][1:]
            out = []
            for t in texts:
                label, cls = t.split(" (detector: ")
                out.append({"id": label, "detector": cls.rstrip("):"), "type": cls.rstrip("):").lower(),
                            "markings": "company name in Bangla" if cls.startswith("Bus") else "", "summary": "x"})
            return completion(json.dumps({"vehicles": out}))
        self.qwen(post)
        res = CA.describe_all(self.view, self.extra, batch=4, workers=2, log=lambda *a: None)
        self.assertEqual((res["described_total"], res["usage"]["mismatched"]), (6, 0))
        again = CA.describe_all(self.view, self.extra, log=lambda *a: None)
        self.assertEqual(again["described_now"], 0)
        c = CA.load(self.view, self.extra)
        r = CA.answer(c, "Find a bus with writing on its side", use_qwen=False)
        self.assertEqual({v["id"] for v in r["vehicles"]}, {2, 3})
        self.assertTrue(r["answer"]["text"].endswith("; all shown."), r["answer"]["text"])

    def test_a_description_of_another_kind_of_vehicle_comes_last(self):
        self.extra.mkdir(parents=True, exist_ok=True)
        (self.extra / "descriptions.json").write_text(json.dumps({"vehicles": {
            "2": {"type": "covered van", "markings": "company name and logo on rear doors", "summary": "van"},
            "3": {"type": "city bus", "markings": "Bengali text on its side", "summary": "bus"}}}))
        c = CA.load(self.view, self.extra)
        self.assertEqual(CA.type_disagrees(c, 2, ["Bus"]), "covered van")
        self.assertEqual(CA.type_disagrees(c, 3, ["Bus"]), "")
        self.assertEqual(CA.type_disagrees(c, 2, None), "")                  # no class asked: no judgement
        r = CA.answer(c, "Find a bus with writing on its side", use_qwen=False)
        self.assertEqual([v["id"] for v in r["vehicles"]], [3, 2])          # 2 matches more words but is a van
        self.assertIn("Qwen's description calls 1 of them something else (covered van 1), so those come last.",
                      r["answer"]["text"])

    def test_vehicles_without_pictures_are_not_counted_as_calls(self):
        for vid in (1, 2):
            for s in self.c.by_id[vid]["sightings"]:
                (self.view / s["crop"]).unlink()
        self.qwen(self.reply([]))
        res = CA.describe_all(self.view, self.extra, batch=2, workers=1, log=lambda *a: None)
        self.assertEqual(res["no_picture"], 2)
        self.assertEqual((res["usage"]["calls"], res["usage"]["failed_calls"]), (2, 0))   # 4 vehicles, 2 a call
        self.assertEqual(res["usage"]["not_in_reply"], 4)


class ApiTests(Scratch):
    def setUp(self):
        super().setUp()
        self.store = Store(self.data / "s.db")
        self.addCleanup(self.store.db.close)
        web = self.data / "web"
        web.mkdir()
        (web / "query.html").write_text("<html>query</html>")
        fa = FakeAuth()
        app = FastAPI()
        app.include_router(api_query.make_router(self.store, fa.current_user, fa.require, "controller", "admin",
                                                 data_dir=self.data, web_dir=web))
        self.app = app

    def call(self, method, path, role=None, body=None, raw=None):
        headers = {"x-role": role} if role else {}
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else b"")
        if data:
            headers["content-type"] = "application/json"
        status, _, out = asgi_call(self.app, method, path, headers, data)
        try:
            return status, json.loads(out or b"null")
        except ValueError:
            return status, out

    def test_status_is_for_staff_only(self):
        st, body = self.call("GET", "/api/query/corridor", "controller")
        self.assertEqual(st, 200)
        self.assertTrue(body["available"])
        self.assertEqual([c["id"] for c in body["cameras"]], ["kuril", "shewra", "kurmitola"])
        self.assertFalse(body["qwen"])
        self.assertIn("busstop_kinds", body["vocab"])
        self.assertGreater(len(body["examples"]), 5)
        self.assertEqual(self.call("GET", "/api/query/corridor", "driver")[0], 403)
        self.assertEqual(self.call("GET", "/api/query/corridor")[0], 401)
        self.assertEqual(self.call("POST", "/api/query/corridor", None, {"question": "x"})[0], 401)

    def test_ask_and_edit(self):
        st, r = self.call("POST", "/api/query/corridor", "controller",
                          {"question": "How many buses passed Kuril between 12:30 and 12:40?", "use_qwen": False})
        self.assertEqual((st, r["mode"], r["answer"]["value"]), (200, "corridor", 2))
        st, r = self.call("POST", "/api/query/corridor", "admin",
                          {"question": "buses", "use_qwen": False,
                           "plan": {"task": "count", "classes": ["Bus"], "cameras": ["kuril"], "t_from": "12:30", "t_to": "12:40"}})
        self.assertEqual((st, r["plan_source"], r["answer"]["value"]), (200, "edited", 2))
        trail = self.store.audit_trail("query", None, None, 10)
        self.assertTrue(any(a.get("action") == "query.corridor" for a in trail))

    def test_bad_requests(self):
        for raw in (b"{bad", b"[1, 2]"):
            self.assertEqual(self.call("POST", "/api/query/corridor", "controller", raw=raw)[0], 400)
        self.assertEqual(self.call("POST", "/api/query/corridor", "controller", {"question": "  "})[0], 400)
        self.assertEqual(self.call("POST", "/api/query/corridor", "controller", {"question": "x" * 501})[0], 400)
        self.assertEqual(self.call("POST", "/api/query/corridor", "controller", {"question": "x", "plan": [1]})[0], 400)

    def test_qwen_questions_are_limited_per_person(self):
        self.qwen(FakeQwen(plan={"task": "count", "classes": ["Bus"]}))
        with mock.patch.object(api_query, "CORRIDOR_QWEN_PER_USER", (1, 600)):
            fa = FakeAuth()
            app = FastAPI()
            app.include_router(api_query.make_router(self.store, fa.current_user, fa.require, "controller", "admin",
                                                     data_dir=self.data, web_dir=self.data / "web"))
            self.app = app
            self.assertEqual(self.call("POST", "/api/query/corridor", "controller", {"question": "how many buses?"})[0], 200)
            st, body = self.call("POST", "/api/query/corridor", "controller", {"question": "how many buses?"})
            self.assertEqual(st, 429)
            self.assertIn("untick Qwen", body["detail"])
            st, _ = self.call("POST", "/api/query/corridor", "controller", {"question": "how many buses?", "use_qwen": False})
            self.assertEqual(st, 200)                                  # the rule parser is not limited

    def test_no_facts_on_the_server(self):
        (self.view / "ask" / "facts.json").unlink()
        st, body = self.call("GET", "/api/query/corridor", "controller")
        self.assertEqual((st, body["available"]), (200, False))
        self.assertEqual(self.call("POST", "/api/query/corridor", "controller", {"question": "how many buses?"})[0], 404)


class BusStopTests(unittest.TestCase):
    def test_lanes_counted_from_the_kerb(self):
        self.assertEqual([BS.lane_index(d, STAND) for d in (-11.0, -8.0, -2.0, 1.0, 4.0)], [0, 1, 2, 3, 4])
        self.assertEqual(BS.lane_name(0), "the bus bay")
        self.assertEqual(BS.lane_name(1), "the 2nd lane from the kerb")
        self.assertEqual(BS.lane_name(2), "the 3rd lane from the kerb")

    def test_standing_runs_bridge_short_gaps(self):
        t = list(range(31))
        v = [0.0 if 5 <= i <= 15 or 17 <= i <= 20 else 3.0 for i in t]
        self.assertEqual(BS.standing_runs(t, [20.0] * 31, v, 5, 60, 5), [(5, 20)])
        self.assertEqual(BS.standing_runs(t, [20.0] * 31, v, 5, 60, 20), [])
        self.assertEqual(BS.standing_runs(t, [80.0] * 31, v, 5, 60, 5), [])           # past the stand

    def test_classify(self):
        self.assertEqual(BS.classify("Bus", 0, 6), "bus_in_bay")
        self.assertEqual(BS.classify("Bus", 1, 6), "bus_outside_bay")
        self.assertEqual(BS.classify("Car", 0, 12), "standing_in_bay")
        self.assertIsNone(BS.classify("Car", 0, 5))
        self.assertIsNone(BS.classify("Car", 1, 100))
        self.assertIsNone(BS.classify("Pedestrian", 0, 100))

    def test_stops_in_paths(self):
        n = 20
        path = {"cls": "Bus", "tid": 9, "colour": "red", "t": [float(i) for i in range(n)],
                "s": [1000.0 + 20.0] * n, "d": [-6.0] * n, "v": [0.2] * n, "f": list(range(n)),
                "boxes": [[0, 0, 10, 10]] * n}
        ev = BS.stops_in_paths([path], 1000.0, STAND, "M1")
        self.assertEqual(len(ev), 1)
        self.assertEqual((ev[0]["kind"], ev[0]["lane"], ev[0]["seconds"]), ("bus_outside_bay", 1, 19.0))
        self.assertIn("2nd lane", BS.describe(dict(ev[0], vehicle_id=None), lambda t: f"t{t:.0f}"))

    def test_whole_seconds_round_half_up_like_the_page(self):
        self.assertEqual([CA.n0(x) for x in (8.5, 9.5, 64.5, 8.49, -2.5)], ["9", "10", "65", "8", "-2"])
        e = {"kind": "bus_outside_bay", "cls": "Bus", "colour": "green", "seconds": 8.5, "t0": 0.0, "t1": 8.5,
             "lane_name": "the 2nd lane from the kerb"}
        self.assertIn("stood 9 s", BS.describe(e, lambda t: f"t{t}"))         # the page's badge says 9 s


if __name__ == "__main__":
    unittest.main()
