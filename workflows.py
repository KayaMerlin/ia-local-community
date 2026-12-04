"""Safe ComfyUI API-format workflow JSON importer, parameter extractor, and override builder."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

MAX_WORKFLOW_BYTES = 2 * 1024 * 1024

EDITABLE_SPECS: dict[str, list[tuple[str, str, str]]] = {
    # class_type -> [(input_key, field_type, display_label)]
    "CLIPTextEncode": [("text", "textarea", "Prompt / Text")],
    "MiniMaxH3ReferenceToVideo": [("prompt", "textarea", "Video Prompt"), ("width", "int", "Width"), ("height", "int", "Height"), ("length", "int", "Frames")],
    "MiniMaxH3ImageToVideo": [("prompt", "textarea", "Video Prompt"), ("width", "int", "Width"), ("height", "int", "Height"), ("length", "int", "Frames")],
    "KSampler": [
        ("seed", "int", "Seed"), ("steps", "int", "Steps"), ("cfg", "float", "CFG"),
        ("sampler_name", "str", "Sampler"), ("scheduler", "str", "Scheduler"), ("denoise", "float", "Denoise"),
    ],
    "KSamplerAdvanced": [
        ("noise_seed", "int", "Seed"), ("steps", "int", "Steps"), ("cfg", "float", "CFG"),
        ("sampler_name", "str", "Sampler"), ("scheduler", "str", "Scheduler"),
    ],
    "RandomNoise": [("noise_seed", "int", "Seed")],
    "FluxGuidance": [("guidance", "float", "Flux Guidance")],
    "EmptyLatentImage": [("width", "int", "Width"), ("height", "int", "Height"), ("batch_size", "int", "Batch Size")],
    "EmptySD3LatentImage": [("width", "int", "Width"), ("height", "int", "Height"), ("batch_size", "int", "Batch Size")],
    "EmptyHunyuanLatentVideo": [("width", "int", "Width"), ("height", "int", "Height"), ("length", "int", "Frames")],
    "EmptyLTXVLatentVideo": [("width", "int", "Width"), ("height", "int", "Height"), ("length", "int", "Frames")],
    "WanImageToVideo": [("width", "int", "Width"), ("height", "int", "Height"), ("length", "int", "Frames")],
    "LTXVImgToVideo": [("width", "int", "Width"), ("height", "int", "Height"), ("length", "int", "Frames"), ("strength", "float", "Strength")],
    "CheckpointLoaderSimple": [("ckpt_name", "str", "Checkpoint")],
    "UNETLoader": [("unet_name", "str", "Diffusion Model"), ("weight_dtype", "str", "Weight Dtype")],
    "UnetLoaderGGUF": [("unet_name", "str", "GGUF Model")],
    "LoraLoader": [("lora_name", "str", "LoRA"), ("strength_model", "float", "LoRA Model Strength"), ("strength_clip", "float", "LoRA CLIP Strength")],
    "LoraLoaderModelOnly": [("lora_name", "str", "LoRA"), ("strength_model", "float", "LoRA Strength")],
    "CLIPLoader": [("clip_name", "str", "Text Encoder"), ("type", "str", "CLIP Type"), ("device", "str", "CLIP Device")],
    "DualCLIPLoader": [("clip_name1", "str", "CLIP 1"), ("clip_name2", "str", "CLIP 2"), ("type", "str", "CLIP Type"), ("device", "str", "CLIP Device")],
    "VAELoader": [("vae_name", "str", "VAE")],
    "LoadImage": [("image", "str", "Input Image")],
    "SaveImage": [("filename_prefix", "str", "Filename Prefix")],
    "SaveVideo": [("filename_prefix", "str", "Filename Prefix")],
}


def validate_api_workflow(data: Any) -> dict[str, dict[str, Any]]:
    """Validate that JSON is a ComfyUI API-format prompt dict ({node_id: {class_type, inputs}})."""
    if not isinstance(data, dict) or not data:
        raise ValueError("Workflow JSON must be a non-empty ComfyUI API prompt object.")
    if "nodes" in data and "links" in data and isinstance(data["nodes"], list):
        raise ValueError(
            "This file is a ComfyUI UI graph export (with 'nodes'/'links'). "
            "In ComfyUI enable Dev Mode and use 'Export (API)' to export an API-format workflow JSON."
        )
    cleaned: dict[str, dict[str, Any]] = {}
    for node_id, spec in data.items():
        if not isinstance(node_id, str) or not node_id.strip():
            raise ValueError("Every workflow node ID must be a non-empty string.")
        if not isinstance(spec, dict) or not isinstance(spec.get("class_type"), str) or not isinstance(spec.get("inputs"), dict):
            raise ValueError(f"Node '{node_id}' is missing valid 'class_type' and 'inputs' fields.")
        cleaned[node_id] = {"class_type": spec["class_type"], "inputs": dict(spec["inputs"])}
    return cleaned


def load_workflow_file(path: Path) -> dict[str, dict[str, Any]]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"Workflow file not found: {resolved}")
    raw = resolved.read_bytes()
    if len(raw) > MAX_WORKFLOW_BYTES:
        raise ValueError("Workflow JSON exceeds the 2 MiB safety limit.")
    try:
        parsed = json.loads(raw.decode("utf-8-sig"))
    except ValueError as exc:
        raise ValueError(f"Invalid workflow JSON: {exc}") from exc
    return validate_api_workflow(parsed)


def extract_editable_fields(graph: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract scalar, non-linked editable fields from a ComfyUI API workflow for form generation."""
    fields: list[dict[str, Any]] = []
    for node_id, spec in graph.items():
        ctype = spec["class_type"]
        inputs = spec.get("inputs") or {}
        specs = EDITABLE_SPECS.get(ctype)
        if not specs:
            continue
        for key, ftype, label in specs:
            if key not in inputs:
                continue
            val = inputs[key]
            # Skip linked node references like ["1", 0]
            if isinstance(val, (list, dict)):
                continue
            fields.append({
                "key": f"{node_id}.{key}",
                "node_id": node_id,
                "class_type": ctype,
                "input": key,
                "type": ftype,
                "label": f"{label} (#{node_id} {ctype})",
                "value": val,
            })
    return fields


def apply_overrides(
    graph: dict[str, dict[str, Any]],
    overrides: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Apply 'node_id.input_key' scalar overrides to a deep copy of a validated API workflow."""
    updated = copy.deepcopy(validate_api_workflow(graph))
    for path_key, raw_value in (overrides or {}).items():
        if "." not in path_key:
            raise ValueError(f"Override key must use 'node_id.input_name' format: {path_key}")
        node_id, input_name = path_key.split(".", 1)
        if node_id not in updated:
            raise ValueError(f"Workflow node not found: {node_id}")
        inputs = updated[node_id]["inputs"]
        if input_name in inputs and isinstance(inputs[input_name], (list, dict)):
            raise ValueError(f"Cannot overwrite linked socket '{path_key}' with a scalar value.")
        existing = inputs.get(input_name)
        spec_type = next(
            (ftype for key, ftype, _ in EDITABLE_SPECS.get(updated[node_id]["class_type"], []) if key == input_name),
            None,
        )
        if spec_type == "float":
            coerced: Any = float(raw_value)
        elif spec_type == "int":
            coerced = int(float(raw_value))
        elif isinstance(existing, bool):
            coerced = bool(raw_value)
        elif isinstance(existing, int):
            coerced = float(raw_value) if isinstance(raw_value, str) and "." in raw_value else int(raw_value)
        elif isinstance(existing, float):
            coerced = float(raw_value)
        else:
            coerced = raw_value
        inputs[input_name] = coerced
    return updated
