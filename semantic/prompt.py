"""Prompt template and goal-JSON parser/validator for the hosted VLM (PLAN E3)."""
import base64
import io
import json
import re

from jsonschema import ValidationError
from PIL import Image

from config import validate

SYSTEM = """You are the slow, semantic layer of a small drone's autonomy stack. A fast reflex network already steers the
drone from raw motion; you decide the mission-level goal. Look at the camera image and answer with ONE JSON object and
nothing else, with exactly these keys:
{"mode": "SEARCH"|"APPROACH"|"INSPECT"|"HOLD"|"ABORT",
 "target": {"label": string, "bearing_deg": number, "seen": boolean},
 "desired_heading_deg": number, "desired_altitude_m": number, "speed_cap": number in [0,1], "rationale": string}
Rules: bearing/heading are degrees relative to the drone's nose, positive = right of the image centre; the image is about
100 degrees wide. SEARCH when the target is not visible; APPROACH when it is visible and far; INSPECT when it fills a
large part of the view; HOLD if unsure; ABORT only for danger. Keep altitude near 2 m and speed_cap at most 0.5."""


def jpeg_b64(rgb, quality=70):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def summarize(neural_activity):
    """Compact text for the model: the decoded reflex if the caller supplies one, else nothing (raw activity is not human-readable)."""
    r = (neural_activity or {}).get("reflex")
    if not r:
        return "Reflex network: no output yet."
    return (f"Reflex network says: steer {r['steer']:+.2f} (+ = right), speed {r['speed']:.2f}, "
            f"confidence the target is in view {r['confidence']:.2f}.")


def build_user_content(frame, neural_activity, mission, last_goal):
    last = "none" if not last_goal else json.dumps({k: last_goal[k] for k in ("mode", "target", "speed_cap")})
    text = f"Mission: {mission}\n{summarize(neural_activity)}\nPrevious goal: {last}\nRespond with the JSON object only."
    return [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": jpeg_b64(frame)}},
            {"type": "text", "text": text}]


def parse_goal(text, t):
    """Extract the first JSON object from the model's text, add the timestamp, validate against the goal schema.
    Raises ValueError/ValidationError on anything unusable (the caller repairs or falls back)."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in reply")
    goal = json.loads(m.group(0))
    goal["t"] = t
    return validate("goal", goal)


def safe_goal(t, reason):
    """What the arbiter gets when the VLM is unusable: stop searching aggressively, hold still."""
    return {"t": t, "mode": "HOLD", "target": {"label": "unknown", "bearing_deg": 0.0, "seen": False},
            "desired_heading_deg": 0.0, "desired_altitude_m": 2.0, "speed_cap": 0.0, "rationale": f"fallback: {reason}"}


__all__ = ["SYSTEM", "build_user_content", "parse_goal", "safe_goal", "ValidationError"]
