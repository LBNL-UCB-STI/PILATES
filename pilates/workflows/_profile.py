from __future__ import annotations

from typing import Dict

from pilates.config.models import PilatesConfig, SettingsLike
from pilates.utils.io import apply_runtime_flags, compute_model_enabled_flags


def ensure_runtime_flags_initialized(settings: SettingsLike) -> Dict[str, bool]:
    """Ensure runtime enablement flags exist on ``settings`` and return them."""
    if isinstance(settings, PilatesConfig):
        return {
            "land_use_enabled": bool(settings.land_use_enabled),
            "vehicle_ownership_model_enabled": bool(
                settings.vehicle_ownership_model_enabled
            ),
            "activity_demand_enabled": bool(settings.activity_demand_enabled),
            "traffic_assignment_enabled": bool(settings.traffic_assignment_enabled),
            "replanning_enabled": bool(settings.replanning_enabled),
        }
    runtime = getattr(settings, "runtime", None)
    runtime_flags = getattr(runtime, "flags", None)
    flags_initialized = bool(getattr(runtime, "flags_initialized", False))
    if runtime_flags is not None and flags_initialized:
        return {
            "land_use_enabled": bool(runtime_flags.land_use_enabled),
            "vehicle_ownership_model_enabled": bool(
                runtime_flags.vehicle_ownership_model_enabled
            ),
            "activity_demand_enabled": bool(runtime_flags.activity_demand_enabled),
            "traffic_assignment_enabled": bool(
                runtime_flags.traffic_assignment_enabled
            ),
            "replanning_enabled": bool(runtime_flags.replanning_enabled),
        }

    enabled_flags = compute_model_enabled_flags(settings)
    apply_runtime_flags(settings, enabled_flags)
    return enabled_flags
