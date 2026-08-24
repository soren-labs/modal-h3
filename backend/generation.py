"""Generation request defaults and FastAPI/Worker-shared parameter resolution."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Literal

PresetName = Literal["base_reference", "base_fast", "turbo"]
TaskName = Literal["t2va", "fl2va"]
ModeName = Literal["base", "turbo"]

ALLOWED_ASPECT_RATIOS = ("16:9", "9:16", "1:1", "4:3", "3:4")
_ASPECT_RE = re.compile(r"^\d+:\d+$")


@dataclass(frozen=True)
class Preset:
    name: PresetName
    mode: Literal["base", "turbo"]
    num_inference_steps: int
    duration_seconds: float = 5.0
    short_edge: int = 768
    aspect_ratio: str = "16:9"
    flow_shift: float = 12.0
    audio_flow_shift: float = 3.0


PRESETS: dict[PresetName, Preset] = {
    "base_reference": Preset(
        name="base_reference",
        mode="base",
        num_inference_steps=50,
    ),
    "base_fast": Preset(
        name="base_fast",
        mode="base",
        num_inference_steps=21,
    ),
    "turbo": Preset(
        name="turbo",
        mode="turbo",
        num_inference_steps=9,
    ),
}

PRESET_TO_MODE = {name: preset.mode for name, preset in PRESETS.items()}
MODE_DEFAULT_PRESET: dict[str, PresetName] = {
    "base": "base_fast",
    "turbo": "turbo",
}


class GenerationParamError(ValueError):
    """Invalid user-facing generation parameter."""


def resolve_generation(
    *,
    prompt: str,
    task: str = "t2va",
    mode: str | None = None,
    preset_name: str | None = None,
    num_inference_steps: int | None = None,
    duration_seconds: float | None = None,
    short_edge: int | None = None,
    aspect_ratio: str | None = None,
    seed: int = 1101,
) -> dict[str, Any]:
    """Merge preset defaults with explicit API/worker overrides."""

    if not str(prompt).strip():
        raise GenerationParamError("prompt must not be empty")
    if task not in {"t2va", "fl2va"}:
        raise GenerationParamError("task must be t2va or fl2va")
    if mode is not None and mode not in {"base", "turbo"}:
        raise GenerationParamError("mode must be base or turbo")

    if preset_name is None:
        preset_name = MODE_DEFAULT_PRESET[mode or "base"]
    if preset_name not in PRESETS:
        raise GenerationParamError(
            f"unknown preset {preset_name!r}; choose {sorted(PRESETS)}"
        )
    preset = PRESETS[preset_name]
    resolved_mode = mode or preset.mode
    if preset.mode != resolved_mode:
        raise GenerationParamError(
            f"preset {preset_name!r} requires mode={preset.mode!r}"
        )

    steps = (
        preset.num_inference_steps
        if num_inference_steps is None
        else int(num_inference_steps)
    )
    duration = (
        preset.duration_seconds
        if duration_seconds is None
        else float(duration_seconds)
    )
    edge = preset.short_edge if short_edge is None else int(short_edge)
    ratio = preset.aspect_ratio if aspect_ratio is None else str(aspect_ratio).strip()

    if not 1 <= steps <= 50:
        raise GenerationParamError("num_inference_steps must be between 1 and 50")
    if not 1.0 <= duration <= 10.0:
        raise GenerationParamError("duration_seconds must be between 1 and 10")
    if not 256 <= edge <= 1080:
        raise GenerationParamError("short_edge must be between 256 and 1080")
    if ratio not in ALLOWED_ASPECT_RATIOS and not _ASPECT_RE.match(ratio):
        raise GenerationParamError(
            f"aspect_ratio must be one of {ALLOWED_ASPECT_RATIOS}"
        )

    return {
        "prompt": str(prompt).strip(),
        "task": task,
        "mode": resolved_mode,
        "preset_name": preset_name,
        "seed": int(seed),
        "num_inference_steps": steps,
        "duration_seconds": duration,
        "short_edge": edge,
        "aspect_ratio": ratio,
        "flow_shift": preset.flow_shift,
        "audio_flow_shift": preset.audio_flow_shift,
    }


def bind_to_deployed_preset(spec: dict[str, Any]) -> dict[str, Any]:
    """Map a request onto a frozen H3Worker preset, or reject it.

    The deployed generate() method does not take steps/duration/resolution
    overrides; it copies those fields from PRESETS[preset_name].
    """

    for name, candidate in PRESETS.items():
        if (
            candidate.mode == spec["mode"]
            and candidate.num_inference_steps == spec["num_inference_steps"]
            and candidate.duration_seconds == spec["duration_seconds"]
            and candidate.short_edge == spec["short_edge"]
            and candidate.aspect_ratio == spec["aspect_ratio"]
        ):
            bound = dict(spec)
            bound["preset_name"] = name
            bound["flow_shift"] = candidate.flow_shift
            bound["audio_flow_shift"] = candidate.audio_flow_shift
            return bound
    raise GenerationParamError(
        "deployed H3Worker only honors frozen presets "
        "(base_reference=50 steps, base_fast=21, turbo=9; all 5.0s, "
        "short_edge=768, aspect_ratio=16:9). Arbitrary duration, resolution, "
        "or step counts require a worker redeploy."
    )


def preset_catalog() -> dict[str, Any]:
    return {
        "presets": {name: asdict(preset) for name, preset in PRESETS.items()},
        "modes": ["base", "turbo"],
        "tasks": ["t2va", "fl2va"],
        "aspect_ratios": list(ALLOWED_ASPECT_RATIOS),
    }
