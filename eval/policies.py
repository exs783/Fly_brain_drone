"""Policies for the episode runner. POLICIES[name](cfg) -> policy(ctx) -> setpoint, ctx = {"header","rgb","truth","food"}.
`hover`, `oracle` and `teacher` are references (oracle/teacher use ground truth); `decoder` is camera-only (D4)."""
from sim.client import make_setpoint
from sim.scenarios import bearing_deg, clip, wrap180


def hover(ctx):
    return make_setpoint()


def oracle(ctx):
    """Pure pursuit on ground-truth bearing: turn toward the food, go forward when roughly facing it."""
    err = wrap180(bearing_deg(ctx["truth"][:2], ctx["food"]) - ctx["header"]["yaw_deg"])
    return make_setpoint(vx=max(0.0, 1 - abs(err) / 60), yaw_rate_dps=clip(2 * err, 60))


def _teacher(cfg):
    from decoder.policy import TeacherDrive
    return TeacherDrive(cfg)


def _decoder(cfg):
    from decoder.policy import DecoderPolicy
    return DecoderPolicy(cfg)


POLICIES = {"hover": lambda cfg: hover, "oracle": lambda cfg: oracle, "teacher": _teacher, "decoder": _decoder}
