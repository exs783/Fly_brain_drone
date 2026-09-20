# flybrain-drone

Fly-brain-guided autonomous drone. See [PLAN.md](PLAN.md) — §3 (design decisions) and §9 (interface contracts) are the contract.

**Control hierarchy (overrides PLAN §3.1 default):** the fly-brain network leads. Its decoded `reflex` drives setpoints; the VLM's `goal` is advisory (mode gating + speed cap). See `control/arbiter.py`.

```
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]' && .venv/bin/pytest
```
