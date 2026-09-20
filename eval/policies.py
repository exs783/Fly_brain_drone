"""Policies for the episode runner: policy(ctx) -> setpoint. ctx = {"header","rgb","truth","food"}.
`oracle` and `hover` are eval-loop sanity references (oracle is privileged: ground truth, not a brain)."""
from sim.client import make_setpoint
from sim.scenarios import bearing_deg, clip, wrap180


def hover(ctx):
    return make_setpoint()


def oracle(ctx):
    """Pure pursuit on ground-truth bearing: turn toward the food, go forward when roughly facing it."""
    err = wrap180(bearing_deg(ctx["truth"][:2], ctx["food"]) - ctx["header"]["yaw_deg"])
    return make_setpoint(vx=max(0.0, 1 - abs(err) / 60), yaw_rate_dps=clip(2 * err, 60))


POLICIES = {"hover": hover, "oracle": oracle}
