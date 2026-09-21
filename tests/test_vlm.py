import json
import time

import numpy as np

from config import load, validate
from semantic.cv_vlm import CvVLM
from semantic.prompt import parse_goal, safe_goal
from semantic.scheduler import AsyncGoalProvider
from semantic.vlm_client import HostedVLM

GOOD = {"mode": "APPROACH", "target": {"label": "food", "bearing_deg": 12.0, "seen": True}, "desired_heading_deg": 12.0,
        "desired_altitude_m": 2.0, "speed_cap": 0.5, "rationale": "yellow sphere ahead-right"}
FRAME = np.full((240, 320, 3), 90, np.uint8)
NA = {"t": 5.0}


def scripted(*replies):
    calls = []

    def transport(messages):
        calls.append(messages)
        r = replies[min(len(calls) - 1, len(replies) - 1)]
        if isinstance(r, Exception):
            raise r
        return r
    transport.calls = calls
    return transport


def test_parse_goal_handles_fenced_json_and_adds_time():
    g = parse_goal("Sure!\n```json\n" + json.dumps(GOOD) + "\n```", 7.5)
    assert g["t"] == 7.5 and validate("goal", g)["mode"] == "APPROACH"


def test_valid_reply_first_try():
    tr = scripted(json.dumps(GOOD))
    g = HostedVLM(tr).decide(FRAME, NA, "find food", None)
    assert g["mode"] == "APPROACH" and len(tr.calls) == 1
    img = tr.calls[0][0]["content"][0]
    assert img["type"] == "image" and img["source"]["media_type"] == "image/jpeg"


def test_malformed_reply_is_repaired_once():
    tr = scripted("I think the food is to the right", json.dumps(GOOD))
    vlm = HostedVLM(tr)
    assert vlm.decide(FRAME, NA, "find food", None)["mode"] == "APPROACH" and len(tr.calls) == 2 and vlm.errors == 1
    assert "not a valid goal" in tr.calls[1][-1]["content"]


def test_schema_violation_repaired_then_falls_back_safely():
    bad = json.dumps({**GOOD, "mode": "DANCE"})
    g = HostedVLM(scripted(bad, bad)).decide(FRAME, NA, "find food", None)
    validate("goal", g)
    assert g["mode"] == "HOLD" and g["speed_cap"] == 0.0 and g["t"] == 5.0


def test_transport_failure_never_raises():
    g = HostedVLM(scripted(TimeoutError("slow"))).decide(FRAME, NA, "find food", None)
    assert g["mode"] == "HOLD" and "TimeoutError" in g["rationale"]
    validate("goal", safe_goal(1.0, "x"))


def test_async_provider_is_non_blocking_caches_and_goes_stale():
    class Slow:
        def decide(self, frame, na, mission, last):
            time.sleep(0.3)
            return CvVLM(load()).decide(frame, na, mission, last)

    p = AsyncGoalProvider(Slow(), hz=1.0, stale_after_s=3.0)
    t0 = time.perf_counter()
    p.update(0.0, FRAME, {})
    assert time.perf_counter() - t0 < 0.1 and p.goal(0.0) is None  # returned immediately, nothing yet
    time.sleep(0.5)
    g = p.goal(1.0)
    assert g is not None and g["t"] == 0.0
    p.update(0.5, FRAME, {})  # not due yet (period 1 s of sim time): no new call
    time.sleep(0.4)
    assert p.goal(1.0)["t"] == 0.0
    assert p.goal(3.5) is None  # older than stale_after_s -> withheld
    p.update(1.0, FRAME, {})  # due
    time.sleep(0.5)
    assert p.goal(1.2)["t"] == 1.0
