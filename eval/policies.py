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


class CvBaseline:
    """B5: the non-brain baseline. Yellow blob in the image -> bearing/range -> the same PID -> arbiter (SEARCH scan when the
    blob is not visible). Camera only, no ground truth."""

    def __init__(self, cfg):
        from control.arbiter import Arbiter
        from decoder.pid_reference import PursuitPID
        from decoder.policy import approach_goal

        self.cfg, self.pid, self.arb, self.goal = cfg, PursuitPID(cfg), Arbiter(cfg), approach_goal
        self.fov = cfg["sim_link"]["camera_fov_deg"]

    def reset(self):
        self.pid.reset()

    def __call__(self, ctx):
        from semantic.cv_vlm import blob_state

        h = ctx["header"]
        b = blob_state(ctx["rgb"], self.fov)
        reflex = self.pid.step(h["t"], b["bearing_deg"], b["range_m"] if b["seen"] else 10.0, b["seen"])
        goal = self.goal(self.cfg, h["t"], "APPROACH" if b["seen"] else "SEARCH", b["bearing_deg"], b["seen"])
        return self.arb.step(reflex, goal, h["t"], altitude_m=h["pos"][2])


def _teacher(cfg):
    from decoder.policy import TeacherDrive
    return TeacherDrive(cfg)


def _decoder(cfg):
    from decoder.policy import DecoderPolicy
    return DecoderPolicy(cfg)


def _stack(cfg):
    from decoder.policy import StackPolicy
    from semantic.cv_vlm import CvVLM
    return StackPolicy(cfg, CvVLM(cfg))


def _stack_novlm(cfg):
    from decoder.policy import StackPolicy
    return StackPolicy(cfg, None)


def _stack_hosted(cfg):  # needs ANTHROPIC_API_KEY; not exercised in the offline overnight runs
    from decoder.policy import StackPolicy
    from semantic.vlm_client import HostedVLM
    return StackPolicy(cfg, HostedVLM())


def _stack_yolo(cfg):  # needs semantic/yolo_weights/food.pt (semantic/yolo_data.py + `yolo train`)
    from decoder.policy import StackPolicy
    from semantic.yolo_vlm import YoloVLM
    return StackPolicy(cfg, YoloVLM(cfg))


POLICIES = {"hover": lambda cfg: hover, "oracle": lambda cfg: oracle, "teacher": _teacher, "decoder": _decoder, "cv": CvBaseline,
            "stack": _stack, "stack_novlm": _stack_novlm, "stack_hosted": _stack_hosted, "stack_yolo": _stack_yolo}
