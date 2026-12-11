"""Public API for the standalone, unofficial RMUC 2026 MuJoCo field loader."""

from .builder import BuilderUnavailable, build_from_official_step, build_runtime_asset_pack
from .boundary_guard import FieldBoundaryGuard
from .download import (
    LAST_REVIEWED_RULEBOOK_PUBLICATION_DATE,
    LAST_REVIEWED_RULEBOOK_SHA256,
    LAST_REVIEWED_RULEBOOK_SIZE,
    LAST_REVIEWED_RULEBOOK_URL,
    LAST_REVIEWED_RULEBOOK_VERSION,
    LAST_RULE_REVIEW_DATE,
    OFFICIAL_RULE_CENTRE,
    OFFICIAL_SOURCE_PAGE,
    OFFICIAL_STEP_PRODUCT,
    OFFICIAL_STEP_SHA256,
    OFFICIAL_STEP_SIZE,
    OFFICIAL_STEP_URL,
    DownloadedStep,
    DownloadError,
    download_official_step,
    verify_official_step,
)
from .display import FieldDisplayController
from .control import ControlCallback, NoOpController, load_controller
from .energy_unit import (
    add_energy_unit,
    add_energy_units,
    default_energy_unit_spec,
    load_field_with_energy_unit,
)
from .exchange import (
    SLOT_PRESET_EULER_DEG,
    ExchangeCriteria,
    ExchangePose,
    ExchangeRandomization,
    ExchangeSession,
    PropSlotEvaluation,
    add_exchange_slot,
    compose_exchange_scene,
    default_exchange_season_spec,
    evaluate_prop_in_slot,
    run_exchange_check,
    slot_pose_for_preset,
)
from .errors import (
    AssetIntegrityError,
    ManifestError,
    MujocoModelError,
    OutOfBoundsError,
    Rmuc2026Error,
)
from .manifest import (
    DEFAULT_RUNTIME_PROFILE,
    RUNTIME_ARTIFACT_TYPE,
    RUNTIME_PROFILE_NAMES,
    FieldAsset,
    ValidationReport,
    verify_asset,
)
from .lite_profile import export_interactive_lite_pack
from .pro_profile import export_pro_pack
from .mjcf import (
    FIELD_ATTACH_PREFIX,
    FIELD_COLLISION_GEOM_NAME,
    HFIELD_NAME,
    UNOFFICIAL_FRICTION_PRESETS,
    apply_friction_preset,
    compose_with_robot,
    inject_exact_heightfield,
    load_model,
)
from .isaac import (
    IsaacHeightfieldInput,
    export_isaac_training_region,
    load_isaac_heightfield,
    load_isaac_training_region,
    load_isaac_training_region_export,
)
from .perimeter_fence import export_fenced_pack, perimeter_fence_contract
from .query import (
    HEIGHTFIELD_CLAIM_BOUNDARY,
    MAX_SPAWN_CANDIDATES,
    HeightFieldData,
    SpawnCandidate,
    SurfaceSample,
    field_bounds,
    find_spawn_candidates,
    height_at,
    load_heightfield,
    surface_at,
)
from .scenarios import SCENARIOS, ScenarioSpec, get_scenario, list_scenarios, scenario_descriptor
from .slope_catalog import (
    FLY_RAMP_SCENARIOS,
    ORDINARY_SLOPE_BANDS,
    SlopeBand,
    SlopePatch,
    catalog_slope_patches,
    slope_catalog,
)
from .slope_routes import screen_slope_route, select_slope_route
from .slope_runtime import SlopeSession, reset_slope_spawn
from .slope_batch import run_slope_batch, run_slope_episode
from .training import MuJoCoScenario, StepResult, TelemetryRecorder
from .training_region import (
    TrainingRegion,
    compose_training_region_with_robot,
    export_training_region,
    load_training_region_model,
)
from .turning import (
    NoOpTurnController,
    TurnCommand,
    TurnController,
    TurnEpisodeResult,
    TurnPhase,
    TurnSpawn,
    load_turn_controller,
    reset_turn_spawn,
    run_turn_batch,
    run_turn_episode,
    screen_turn_spawns,
    turn_phase,
    turn_phase_registry,
    turn_spawn_manifest,
)

__all__ = [
    "AssetIntegrityError",
    "BuilderUnavailable",
    "DownloadedStep",
    "DownloadError",
    "DEFAULT_RUNTIME_PROFILE",
    "FIELD_ATTACH_PREFIX",
    "FIELD_COLLISION_GEOM_NAME",
    "FieldAsset",
    "FieldBoundaryGuard",
    "FieldDisplayController",
    "export_interactive_lite_pack",
    "export_pro_pack",
    "ControlCallback",
    "NoOpController",
    "HEIGHTFIELD_CLAIM_BOUNDARY",
    "HFIELD_NAME",
    "HeightFieldData",
    "IsaacHeightfieldInput",
    "LAST_REVIEWED_RULEBOOK_PUBLICATION_DATE",
    "LAST_REVIEWED_RULEBOOK_SHA256",
    "LAST_REVIEWED_RULEBOOK_SIZE",
    "LAST_REVIEWED_RULEBOOK_URL",
    "LAST_REVIEWED_RULEBOOK_VERSION",
    "LAST_RULE_REVIEW_DATE",
    "JumpProbeConfig",
    "LandingProfile",
    "ManifestError",
    "MAX_SPAWN_CANDIDATES",
    "MujocoModelError",
    "OFFICIAL_SOURCE_PAGE",
    "OFFICIAL_RULE_CENTRE",
    "OFFICIAL_STEP_PRODUCT",
    "OFFICIAL_STEP_SHA256",
    "OFFICIAL_STEP_SIZE",
    "OFFICIAL_STEP_URL",
    "OutOfBoundsError",
    "RUNTIME_ARTIFACT_TYPE",
    "RUNTIME_PROFILE_NAMES",
    "Rmuc2026Error",
    "MuJoCoScenario",
    "SCENARIOS",
    "ScenarioSpec",
    "FLY_RAMP_SCENARIOS",
    "FlyRampProgress",
    "FlyRampSession",
    "ORDINARY_SLOPE_BANDS",
    "SlopeBand",
    "SlopePatch",
    "SlopeSession",
    "run_slope_batch",
    "run_slope_episode",
    "SpawnCandidate",
    "StepResult",
    "SurfaceSample",
    "ValidationReport",
    "UNOFFICIAL_FRICTION_PRESETS",
    "TelemetryRecorder",
    "TrainingRegion",
    "apply_friction_preset",
    "audit_fly_ramp_source_overlap",
    "add_energy_unit",
    "add_energy_units",
    "add_exchange_slot",
    "build_from_official_step",
    "build_runtime_asset_pack",
    "compose_exchange_scene",
    "compose_with_robot",
    "compose_training_region_with_robot",
    "default_energy_unit_spec",
    "default_exchange_season_spec",
    "download_official_step",
    "evaluate_prop_in_slot",
    "ExchangeCriteria",
    "ExchangePose",
    "ExchangeRandomization",
    "ExchangeSession",
    "PropSlotEvaluation",
    "SLOT_PRESET_EULER_DEG",
    "run_exchange_check",
    "slot_pose_for_preset",
    "field_bounds",
    "fly_cases",
    "fly_route_descriptor",
    "export_fenced_pack",
    "export_training_region",
    "export_isaac_training_region",
    "find_spawn_candidates",
    "height_at",
    "inject_exact_heightfield",
    "load_heightfield",
    "load_field_with_energy_unit",
    "load_model",
    "load_training_region_model",
    "load_controller",
    "load_turn_controller",
    "load_isaac_heightfield",
    "load_isaac_training_region",
    "load_isaac_training_region_export",
    "get_scenario",
    "list_scenarios",
    "measure_runtime_landing_profile",
    "perimeter_fence_contract",
    "run_fixed_fly_ramp_jump_probe",
    "run_fly_batch",
    "run_fly_episode",
    "run_turn_batch",
    "run_turn_episode",
    "reset_turn_spawn",
    "screen_turn_spawns",
    "surface_at",
    "scenario_descriptor",
    "catalog_slope_patches",
    "slope_catalog",
    "screen_slope_route",
    "select_slope_route",
    "reset_slope_spawn",
    "NoOpTurnController",
    "TurnCommand",
    "TurnController",
    "TurnEpisodeResult",
    "TurnPhase",
    "TurnSpawn",
    "turn_phase",
    "turn_phase_registry",
    "turn_spawn_manifest",
    "verify_asset",
    "verify_official_step",
]

__version__ = "2.1.3"

# The RMUC 2026 fly-ramp API keeps its 1.x top-level names but now lives in
# rmuc_mujoco.seasons.rmuc2026; it is imported on first use.
_RMUC2026_EXPORTS = {
    "FlyRampProgress": "fly_progress",
    "FlyRampSession": "fly_runtime",
    "JumpProbeConfig": "jump_probe",
    "LandingProfile": "jump_probe",
    "audit_fly_ramp_source_overlap": "ramp_source_audit",
    "fly_cases": "fly_batch",
    "fly_route_descriptor": "fly_routes",
    "measure_runtime_landing_profile": "jump_probe",
    "run_fixed_fly_ramp_jump_probe": "jump_probe",
    "run_fly_batch": "fly_batch",
    "run_fly_episode": "fly_batch",
}


def __getattr__(name: str):
    module = _RMUC2026_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(f"{__name__}.seasons.rmuc2026.{module}"), name)
    globals()[name] = value
    return value
