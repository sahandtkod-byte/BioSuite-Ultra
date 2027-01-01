"""Built-in ML plugin: exposes offline model listing and prediction as capabilities."""
from __future__ import annotations

from ..plugins.base import CapabilityPlugin
from ..plugins.errors import INVALID_ARGUMENTS, PluginError
from ..plugins.manifest import PluginCapability, PluginManifest
from .errors import ModelNotFoundError
from .models import get_model_registry

_PREDICT_INPUT = {
    "type": "object",
    "properties": {
        "sequence": {"type": "string", "minLength": 1, "maxLength": 1_000_000},
        "model": {"type": "string", "minLength": 1, "maxLength": 64},
    },
    "required": ["sequence", "model"],
    "additionalProperties": False,
}
_PREDICT_OUTPUT = {
    "type": "object",
    "properties": {
        "model": {"type": "string"},
        "label": {"type": "string"},
        "probability": {"type": "number"},
        "abstained": {"type": "boolean"},
        "scores": {"type": "object"},
    },
    "required": ["model", "label", "probability", "abstained", "scores"],
    "additionalProperties": False,
}
_LIST_OUTPUT = {
    "type": "object",
    "properties": {"models": {"type": "array", "items": {"type": "object"}}},
    "required": ["models"],
    "additionalProperties": False,
}


class MLPlugin(CapabilityPlugin):
    """Expose the built-in k-mer models through the headless plugin registry."""

    manifest = PluginManifest(
        name="ml",
        version="0.1.0",
        description="Offline lightweight k-mer models: list models and predict a sequence label.",
        author="BioSuite Ultra",
        capabilities=(
            PluginCapability(
                id="list_models",
                title="List offline ML models",
                summary="List the built-in k-mer models with their model cards.",
                input_schema={"type": "object", "properties": {}, "required": [],
                              "additionalProperties": False},
                output_schema=_LIST_OUTPUT,
                handler="list_models",
                safety_class="read_only",
            ),
            PluginCapability(
                id="predict_sequence",
                title="Predict a sequence label",
                summary="Classify a DNA or protein sequence with a built-in k-mer logistic model.",
                input_schema=_PREDICT_INPUT,
                output_schema=_PREDICT_OUTPUT,
                handler="predict_sequence",
                safety_class="read_only",
            ),
        ),
        ui={"kind": "none"},
        permissions={"fs_scope": "none", "network": False, "subprocess": False},
        dependencies=("numpy",),
    )

    def list_models(self) -> dict:
        """Return the public card of every built-in model."""
        return {"models": get_model_registry().list_models()}

    def predict_sequence(self, sequence: str, model: str) -> dict:
        """Classify *sequence* with *model*; bad input becomes INVALID_ARGUMENTS."""
        try:
            prediction = get_model_registry().predict(model, sequence)
        except (ModelNotFoundError, ValueError) as exc:
            raise PluginError(INVALID_ARGUMENTS, str(exc)) from exc
        return prediction.to_dict()
