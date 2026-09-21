"""E3: VLM clients (PLAN section 9.4). `HostedVLM` calls the Anthropic Messages API; the transport is injectable so tests (and
offline CI) never need a network or key. Malformed output is repaired once, then replaced by a safe HOLD goal: it never raises."""
import json
import os

from jsonschema import ValidationError

from semantic.prompt import SYSTEM, build_user_content, parse_goal, safe_goal

API_URL = "https://api.anthropic.com/v1/messages"


def anthropic_transport(model, api_key=None, timeout_s=20.0, max_tokens=400):
    """Default transport: payload(list of messages) -> reply text. Needs ANTHROPIC_API_KEY (or api_key)."""
    import requests

    key = api_key or os.environ["ANTHROPIC_API_KEY"]

    def call(messages):
        r = requests.post(API_URL, timeout=timeout_s, headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                          data=json.dumps({"model": model, "max_tokens": max_tokens, "system": SYSTEM, "messages": messages}))
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"])
    return call


class HostedVLM:
    def __init__(self, transport=None, model="claude-haiku-4-5-20251001"):
        self.transport = transport or anthropic_transport(model)
        self.errors = 0  # replies that needed repair or fell back (for logging)

    def decide(self, frame, neural_activity, mission, last_goal):
        t = neural_activity["t"]
        messages = [{"role": "user", "content": build_user_content(frame, neural_activity, mission, last_goal)}]
        try:
            reply = self.transport(messages)
        except Exception as e:  # network, auth, timeout: never crash the loop
            self.errors += 1
            return safe_goal(t, f"vlm call failed: {type(e).__name__}")
        try:
            return parse_goal(reply, t)
        except (ValueError, ValidationError) as first:
            self.errors += 1
            messages += [{"role": "assistant", "content": reply or "(empty)"},
                         {"role": "user", "content": f"That was not a valid goal ({str(first)[:200]}). Reply with ONLY the JSON object."}]
            try:
                return parse_goal(self.transport(messages), t)
            except Exception as e:
                return safe_goal(t, f"unusable reply: {type(e).__name__}")
