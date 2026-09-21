"""Config + JSON-schema boundary validation. Every module speaks the schemas in schemas/."""
import json
from pathlib import Path

import jsonschema
import yaml

_HERE = Path(__file__).parent
_SCHEMAS = {p.stem: json.loads(p.read_text()) for p in (_HERE / "schemas").glob("*.json")}
# built once: jsonschema.validate() re-checks the schema itself on every call (~5 ms, 60% of a policy step)
_VALIDATORS = {name: jsonschema.Draft202012Validator(schema) for name, schema in _SCHEMAS.items()}


def load(path=None):
    return yaml.safe_load(Path(path or _HERE / "default.yaml").read_text())


def validate(name, obj):
    """Raise jsonschema.ValidationError if obj violates schema `name`; returns obj."""
    _VALIDATORS[name].validate(obj)
    if name == "neural_activity" and len(obj["cell_order"]) != len(obj["activity"]):
        raise jsonschema.ValidationError("cell_order and activity length differ")
    return obj
