"""Parametric 3D exchange-slot simulation, scene composition and evaluation.

The base RMUC runtime pack uses a single-valued 2.5D heightfield for static
terrain collision, which turns hollow exchange cavities into solid blocks.
This module provides opt-in 3D convex-stave exchange slots, multi-unit scene
composition with external robots, insertion/hold evaluation and deterministic
physics checks without mutating verified field packs.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from .control import ControlCallback, NoOpController, load_controller
from .energy_unit import (
    DEFAULT_QUAT,
    _finite_triplet,
    _normalized_quat,
    _validate_name,
    add_energy_units,
)
from .errors import MujocoModelError
from .manifest import DEFAULT_RUNTIME_PROFILE, FieldAsset
from .mjcf import (
    FIELD_ATTACH_PREFIX,
    FIELD_COLLISION_GEOM_NAME,
    HFIELD_NAME,
    _compile_spec,
    _load_spec,
    _mujoco,
    _strip_embedded_field_scene,
    apply_friction_preset,
    inject_exact_heightfield,
)
from .query import field_bounds, find_spawn_candidates, surface_at
from .seasons import RMUC2026, ExchangeSeasonSpec, ExchangeSlotSpec
from .training import StepResult, TelemetryRecorder


EXCHANGE_CHECK_ARTIFACT_TYPE = "rmuc_exchange_cavity_physics_check"
SLOT_CONTACT_SOLREF = (0.02, 1.0)


def _euler_xyz_deg_to_matrix(euler_xyz_deg: Sequence[float]) -> np.ndarray:
    roll, pitch, yaw = (math.radians(float(angle)) for angle in euler_xyz_deg)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _matrix_to_quat_wxyz(rotation: np.ndarray) -> tuple[float, float, float, float]:
    r = np.asarray(rotation, dtype=np.float64)
    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    return _normalized_quat((w, x, y, z))


def _euler_xyz_deg_to_quat_wxyz(
    euler_xyz_deg: Sequence[float],
) -> tuple[float, float, float, float]:
    return _matrix_to_quat_wxyz(_euler_xyz_deg_to_matrix(euler_xyz_deg))


def _quat_mul_wxyz(q1: Sequence[float], q2: Sequence[float]) -> tuple[float, float, float, float]:
    w1, x1, y1, z1 = (float(v) for v in q1)
    w2, x2, y2, z2 = (float(v) for v in q2)
    return _normalized_quat(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        )
    )


def default_exchange_season_spec() -> ExchangeSeasonSpec:
    """Return the default RMUC 2026 exchange season specification."""

    assert RMUC2026.exchange_spec is not None
    return RMUC2026.exchange_spec


# Local +Z points into the exchange cavity (mouth -> backstop).
SLOT_PRESET_EULER_DEG: Mapping[str, tuple[float, float, float]] = {
    "horizontal": (0.0, 90.0, 0.0),
    "vertical_top": (180.0, 0.0, 0.0),
    "tilted_up": (0.0, 105.0, 0.0),
    "angled_yaw": (0.0, 100.0, 20.0),
}


@dataclass(frozen=True)
class ExchangePose:
    """World-frame pose of an exchange slot mouth (local +Z points into cavity)."""

    position_xyz_m: tuple[float, float, float]
    euler_xyz_deg: tuple[float, float, float] = (0.0, 90.0, 0.0)

    def __post_init__(self) -> None:
        _finite_triplet(self.position_xyz_m, label="position_xyz_m")
        _finite_triplet(self.euler_xyz_deg, label="euler_xyz_deg")

    @property
    def rotation_matrix(self) -> np.ndarray:
        return _euler_xyz_deg_to_matrix(self.euler_xyz_deg)

    @property
    def quat_wxyz(self) -> tuple[float, float, float, float]:
        return _matrix_to_quat_wxyz(self.rotation_matrix)

    @property
    def insertion_axis_world(self) -> tuple[float, float, float]:
        axis = self.rotation_matrix[:, 2]
        return (float(axis[0]), float(axis[1]), float(axis[2]))

    def to_dict(self) -> dict[str, object]:
        return {
            "position_xyz_m": [float(v) for v in self.position_xyz_m],
            "euler_xyz_deg": [float(v) for v in self.euler_xyz_deg],
            "quat_wxyz": [float(v) for v in self.quat_wxyz],
            "insertion_axis_world": list(self.insertion_axis_world),
        }


def slot_pose_for_preset(
    preset: str,
    position_xyz_m: tuple[float, float, float],
    *,
    yaw_offset_deg: float = 0.0,
) -> ExchangePose:
    """Build an ExchangePose from a named orientation preset."""

    if preset not in SLOT_PRESET_EULER_DEG:
        choices = ", ".join(SLOT_PRESET_EULER_DEG)
        raise ValueError(f"unknown slot preset {preset!r}; choose one of: {choices}")
    if not math.isfinite(yaw_offset_deg):
        raise ValueError("yaw_offset_deg must be finite")
    roll, pitch, yaw = SLOT_PRESET_EULER_DEG[preset]
    return ExchangePose(
        position_xyz_m=_finite_triplet(position_xyz_m, label="position_xyz_m"),
        euler_xyz_deg=(roll, pitch, yaw + float(yaw_offset_deg)),
    )


@dataclass(frozen=True)
class ExchangeCriteria:
    """Insertion, alignment, stability and hold thresholds for exchange judgement."""

    min_center_depth_m: float = 0.045
    max_center_depth_m: float = 0.145
    max_radial_offset_m: float = 0.020
    max_axis_tilt_deg: float = 15.0
    max_linear_speed_mps: float = 0.05
    max_angular_speed_rad_s: float = 0.50
    hold_duration_s: float = 0.50
    require_solid_end_first: bool = False
    approach_radius_m: float = 0.15
    approach_front_distance_m: float = 0.20

    def __post_init__(self) -> None:
        for name in (
            "min_center_depth_m",
            "max_center_depth_m",
            "max_radial_offset_m",
            "max_axis_tilt_deg",
            "max_linear_speed_mps",
            "max_angular_speed_rad_s",
            "hold_duration_s",
            "approach_radius_m",
            "approach_front_distance_m",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.max_center_depth_m <= self.min_center_depth_m:
            raise ValueError("max_center_depth_m must exceed min_center_depth_m")
        if self.max_radial_offset_m <= 0.0:
            raise ValueError("max_radial_offset_m must be positive")
        if not 0.0 < self.max_axis_tilt_deg <= 90.0:
            raise ValueError("max_axis_tilt_deg must be in (0, 90]")
        if self.max_linear_speed_mps <= 0.0 or self.max_angular_speed_rad_s <= 0.0:
            raise ValueError("speed thresholds must be positive")
        if self.hold_duration_s < 0.0:
            raise ValueError("hold_duration_s must be non-negative")

    @classmethod
    def from_season_spec(cls, spec: ExchangeSeasonSpec) -> "ExchangeCriteria":
        return cls(
            min_center_depth_m=spec.default_min_center_depth_m,
            max_center_depth_m=spec.slot.cavity_depth_m + 0.010,
            max_radial_offset_m=spec.default_max_radial_offset_m,
            max_axis_tilt_deg=spec.default_max_axis_tilt_deg,
            hold_duration_s=spec.default_hold_duration_s,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "min_center_depth_m": float(self.min_center_depth_m),
            "max_center_depth_m": float(self.max_center_depth_m),
            "max_radial_offset_m": float(self.max_radial_offset_m),
            "max_axis_tilt_deg": float(self.max_axis_tilt_deg),
            "max_linear_speed_mps": float(self.max_linear_speed_mps),
            "max_angular_speed_rad_s": float(self.max_angular_speed_rad_s),
            "hold_duration_s": float(self.hold_duration_s),
            "require_solid_end_first": bool(self.require_solid_end_first),
            "approach_radius_m": float(self.approach_radius_m),
            "approach_front_distance_m": float(self.approach_front_distance_m),
        }


@dataclass(frozen=True)
class ExchangeRandomization:
    """Optional deterministic domain randomization ranges applied on reset()."""

    slot_position_noise_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    slot_euler_noise_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    prop_position_noise_xy_m: tuple[float, float] = (0.0, 0.0)
    prop_yaw_noise_deg: float = 0.0
    mass_scale_range: tuple[float, float] = (1.0, 1.0)
    friction_scale_range: tuple[float, float] = (1.0, 1.0)

    def __post_init__(self) -> None:
        pos = _finite_triplet(self.slot_position_noise_xyz_m, label="slot_position_noise_xyz_m")
        ang = _finite_triplet(self.slot_euler_noise_deg, label="slot_euler_noise_deg")
        if any(v < 0.0 for v in pos) or any(v < 0.0 for v in ang):
            raise ValueError("slot noise amplitudes must be non-negative")
        if len(self.prop_position_noise_xy_m) != 2 or any(
            not math.isfinite(float(v)) or float(v) < 0.0 for v in self.prop_position_noise_xy_m
        ):
            raise ValueError("prop_position_noise_xy_m must be two non-negative finite numbers")
        if not math.isfinite(self.prop_yaw_noise_deg) or self.prop_yaw_noise_deg < 0.0:
            raise ValueError("prop_yaw_noise_deg must be non-negative and finite")
        for label, pair in (
            ("mass_scale_range", self.mass_scale_range),
            ("friction_scale_range", self.friction_scale_range),
        ):
            if (
                len(pair) != 2
                or any(not math.isfinite(float(v)) or float(v) <= 0.0 for v in pair)
                or float(pair[0]) > float(pair[1])
            ):
                raise ValueError(f"{label} must be a positive (low, high) pair with low <= high")


@dataclass(frozen=True)
class PropSlotEvaluation:
    """Instantaneous kinematic and contact evaluation of one prop in one slot."""

    prop_name: str
    slot_name: str
    center_depth_m: float
    leading_tip_depth_m: float
    radial_offset_m: float
    axis_tilt_deg: float
    linear_speed_mps: float
    angular_speed_rad_s: float
    slot_contact_count: int
    max_penetration_m: float
    approached: bool
    entered: bool
    pose_seated: bool
    settled: bool
    seated: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "prop_name": self.prop_name,
            "slot_name": self.slot_name,
            "center_depth_m": float(self.center_depth_m),
            "leading_tip_depth_m": float(self.leading_tip_depth_m),
            "radial_offset_m": float(self.radial_offset_m),
            "axis_tilt_deg": float(self.axis_tilt_deg),
            "linear_speed_mps": float(self.linear_speed_mps),
            "angular_speed_rad_s": float(self.angular_speed_rad_s),
            "slot_contact_count": int(self.slot_contact_count),
            "max_penetration_m": float(self.max_penetration_m),
            "approached": bool(self.approached),
            "entered": bool(self.entered),
            "pose_seated": bool(self.pose_seated),
            "settled": bool(self.settled),
            "seated": bool(self.seated),
        }


def _validate_slot_spec(slot_spec: ExchangeSlotSpec) -> None:
    if (
        not math.isfinite(slot_spec.cavity_inner_diameter_m)
        or slot_spec.cavity_inner_diameter_m <= 0.0
    ):
        raise ValueError("cavity_inner_diameter_m must be positive")
    if not math.isfinite(slot_spec.cavity_depth_m) or slot_spec.cavity_depth_m <= 0.0:
        raise ValueError("cavity_depth_m must be positive")
    if not math.isfinite(slot_spec.wall_thickness_m) or slot_spec.wall_thickness_m <= 0.0:
        raise ValueError("wall_thickness_m must be positive")
    if not math.isfinite(slot_spec.back_thickness_m) or slot_spec.back_thickness_m <= 0.0:
        raise ValueError("back_thickness_m must be positive")
    if (
        not math.isfinite(slot_spec.lead_in_chamfer_depth_m)
        or slot_spec.lead_in_chamfer_depth_m < 0.0
    ):
        raise ValueError("lead_in_chamfer_depth_m must be non-negative")
    if slot_spec.lead_in_chamfer_depth_m > 0.0 and (
        not math.isfinite(slot_spec.lead_in_mouth_diameter_m)
        or slot_spec.lead_in_mouth_diameter_m < slot_spec.cavity_inner_diameter_m
    ):
        raise ValueError("lead_in_mouth_diameter_m must be >= cavity_inner_diameter_m")
    if int(slot_spec.ring_segments) < 6:
        raise ValueError("ring_segments must be at least 6")


def add_exchange_slot(
    spec: Any,
    *,
    name: str = "rmuc2026_exchange_slot",
    pose: ExchangePose,
    slot_spec: ExchangeSlotSpec | None = None,
    friction: tuple[float, float, float] | None = None,
    contype: int = 1,
    conaffinity: int = 1,
) -> dict[str, object]:
    """Add a static 3D hollow exchange cavity with lead-in chamfer to an MjSpec.

    The body origin sits at the cavity mouth centre and its local +Z axis points
    into the cavity toward the backstop.  All collision geoms are convex boxes
    and a backstop cylinder so MuJoCo never convex-hulls across the opening.
    """

    _validate_name(name, label="exchange-slot")
    if not hasattr(spec, "worldbody"):
        raise ValueError("spec must be a MuJoCo MjSpec")
    resolved_spec = slot_spec or default_exchange_season_spec().slot
    _validate_slot_spec(resolved_spec)
    contact_friction = _finite_triplet(
        resolved_spec.default_friction if friction is None else friction,
        label="friction",
    )
    if any(v <= 0.0 for v in contact_friction):
        raise ValueError("exchange-slot friction values must be positive")

    mujoco = _mujoco()
    r_in = resolved_spec.cavity_inner_diameter_m / 2.0
    wall_t = resolved_spec.wall_thickness_m
    depth = resolved_spec.cavity_depth_m
    back_t = resolved_spec.back_thickness_m
    n_seg = int(resolved_spec.ring_segments)

    body = spec.worldbody.add_body(
        name=name,
        pos=list(pose.position_xyz_m),
        quat=list(pose.quat_wxyz),
    )

    geom_names: list[str] = []
    # Cavity cylindrical staves spanning z in [0, depth], inner apothem = r_in.
    r_mid = r_in + wall_t / 2.0
    stave_half_y = (r_in + wall_t) * math.tan(math.pi / n_seg)
    for index in range(n_seg):
        theta = math.tau * index / n_seg
        geom_name = f"{name}_wall_{index}"
        body.add_geom(
            name=geom_name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[r_mid * math.cos(theta), r_mid * math.sin(theta), depth / 2.0],
            quat=[math.cos(theta / 2.0), 0.0, 0.0, math.sin(theta / 2.0)],
            size=[wall_t / 2.0, stave_half_y, depth / 2.0],
            friction=contact_friction,
            solref=list(SLOT_CONTACT_SOLREF),
            contype=int(contype),
            conaffinity=int(conaffinity),
            rgba=[0.22, 0.26, 0.32, 0.92],
        )
        geom_names.append(geom_name)

    # Solid backstop closing the cavity at z = depth.
    backstop_name = f"{name}_backstop"
    body.add_geom(
        name=backstop_name,
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, depth + back_t / 2.0],
        size=[r_in + wall_t, back_t / 2.0],
        friction=contact_friction,
        solref=list(SLOT_CONTACT_SOLREF),
        contype=int(contype),
        conaffinity=int(conaffinity),
        rgba=[0.18, 0.22, 0.28, 1.0],
    )
    geom_names.append(backstop_name)

    # Optional flared lead-in chamfer funnel spanning z in [-chamfer_depth, 0].
    chamfer_depth = resolved_spec.lead_in_chamfer_depth_m
    r_mouth = resolved_spec.lead_in_mouth_diameter_m / 2.0
    delta_r = r_mouth - r_in
    if chamfer_depth > 0.0 and delta_r > 1.0e-6:
        slant_len = math.hypot(delta_r, chamfer_depth)
        alpha = math.atan2(delta_r, chamfer_depth)
        chamfer_t = min(wall_t, 0.015)
        r_face = 0.5 * (r_in + r_mouth)
        z_face = -0.5 * chamfer_depth
        r_center = r_face + 0.5 * chamfer_t * math.cos(alpha)
        z_center = z_face + 0.5 * chamfer_t * math.sin(alpha)
        chamfer_half_y = (r_mouth + chamfer_t) * math.tan(math.pi / n_seg)
        q_pitch = (math.cos(-alpha / 2.0), 0.0, math.sin(-alpha / 2.0), 0.0)
        for index in range(n_seg):
            theta = math.tau * index / n_seg
            q_yaw = (math.cos(theta / 2.0), 0.0, 0.0, math.sin(theta / 2.0))
            quat = _quat_mul_wxyz(q_yaw, q_pitch)
            geom_name = f"{name}_chamfer_{index}"
            body.add_geom(
                name=geom_name,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[r_center * math.cos(theta), r_center * math.sin(theta), z_center],
                quat=list(quat),
                size=[chamfer_t / 2.0, chamfer_half_y, slant_len / 2.0],
                friction=contact_friction,
                solref=list(SLOT_CONTACT_SOLREF),
                contype=int(contype),
                conaffinity=int(conaffinity),
                rgba=[0.85, 0.55, 0.16, 0.90],
            )
            geom_names.append(geom_name)

    mouth_site = f"{name}_mouth"
    target_site = f"{name}_target"
    body.add_site(
        name=mouth_site,
        pos=[0.0, 0.0, 0.0],
        size=[0.008, 0.008, 0.008],
        rgba=[0.15, 0.85, 0.30, 0.75],
    )
    body.add_site(
        name=target_site,
        pos=[0.0, 0.0, depth / 2.0],
        size=[0.008, 0.008, 0.008],
        rgba=[0.15, 0.75, 0.95, 0.75],
    )

    return {
        "status": "OPTIONAL_PARAMETRIC_3D_CAVITY_PROXY",
        "body_name": name,
        "slot_kind": resolved_spec.slot_kind,
        "mouth_site_name": mouth_site,
        "target_site_name": target_site,
        "geom_names": geom_names,
        "physical_geoms": len(geom_names),
        "cavity_inner_diameter_m": resolved_spec.cavity_inner_diameter_m,
        "cavity_depth_m": resolved_spec.cavity_depth_m,
        "wall_thickness_m": resolved_spec.wall_thickness_m,
        "back_thickness_m": resolved_spec.back_thickness_m,
        "lead_in_chamfer_depth_m": resolved_spec.lead_in_chamfer_depth_m,
        "lead_in_mouth_diameter_m": resolved_spec.lead_in_mouth_diameter_m,
        "ring_segments": n_seg,
        "pose": pose.to_dict(),
        "friction": list(contact_friction),
        "friction_is_official": False,
        "claim_boundary": resolved_spec.claim_boundary,
    }


def _select_field_anchor(
    asset: FieldAsset, anchor_xy_m: tuple[float, float] | None
) -> tuple[float, float, float, str]:
    if anchor_xy_m is not None:
        x_m, y_m = float(anchor_xy_m[0]), float(anchor_xy_m[1])
        if not (math.isfinite(x_m) and math.isfinite(y_m)):
            raise ValueError("anchor_xy_m must contain finite numbers")
        sample = surface_at(asset, x_m, y_m, window_radius_m=0.06)
        return (x_m, y_m, float(sample.height_m), "caller_anchor_xy")
    try:
        candidates = find_spawn_candidates(
            asset,
            count=1,
            footprint_radius_m=0.35,
            boundary_margin_m=0.50,
            max_slope_deg=5.0,
            max_relief_m=0.02,
        )
    except Exception:
        candidates = []
    if candidates:
        cand = candidates[0]
        return (
            float(cand.x_m),
            float(cand.y_m),
            float(cand.ground_height_m),
            "screened_flat_spawn",
        )
    low, high = field_bounds(asset)
    cx = 0.5 * (float(low[0]) + float(high[0]))
    cy = 0.5 * (float(low[1]) + float(high[1]))
    sample = surface_at(asset, cx, cy, window_radius_m=0.05)
    return (cx, cy, float(sample.height_m), "field_center_fallback")


def compose_exchange_scene(
    asset: FieldAsset | str | Path | None = None,
    *,
    robot_xml: str | Path | None = None,
    slots: Sequence[Mapping[str, Any]] | None = None,
    props: Sequence[Mapping[str, Any]] | None = None,
    slot_preset: str = "horizontal",
    unit_count: int = 1,
    anchor_xy_m: tuple[float, float] | None = None,
    profile: str = DEFAULT_RUNTIME_PROFILE,
    friction_preset: str | None = None,
    season_spec: ExchangeSeasonSpec | None = None,
    prop_collision_mesh: str | Path | None = None,
    timestep_s: float = 0.002,
    add_flat_floor: bool = True,
) -> tuple[Any, Any, dict[str, Any]]:
    """Compose a MuJoCo exchange scene with optional field, robot, slots and props.

    When ``asset`` is supplied, exact NPZ heightfield samples are injected into
    the compiled model without mutating the verified pack.  When ``asset`` is
    omitted, a standalone synthetic floor scene is compiled for fast local
    manipulation tests.
    """

    if unit_count < 1:
        raise ValueError("unit_count must be at least 1")
    if not math.isfinite(timestep_s) or timestep_s <= 0.0:
        raise ValueError("timestep_s must be positive and finite")

    mujoco = _mujoco()
    resolved_asset: FieldAsset | None = None
    if asset is not None:
        resolved_asset = (
            asset if isinstance(asset, FieldAsset) else FieldAsset.open(asset, verify=True)
        )
        if not resolved_asset.hashes_verified:
            raise MujocoModelError("exchange scene composition requires a hash-verified field pack")

    if season_spec is not None:
        exchange_spec = season_spec
        season_spec_source = "caller_override"
    elif resolved_asset is not None and resolved_asset.season.exchange_spec is not None:
        exchange_spec = resolved_asset.season.exchange_spec
        season_spec_source = f"season:{resolved_asset.season.id}"
    else:
        exchange_spec = default_exchange_season_spec()
        season_spec_source = "default_rmuc2026_fallback"

    if resolved_asset is not None:
        anchor_x, anchor_y, anchor_z, anchor_source = _select_field_anchor(
            resolved_asset, anchor_xy_m
        )
    else:
        anchor_x = 0.0 if anchor_xy_m is None else float(anchor_xy_m[0])
        anchor_y = 0.0 if anchor_xy_m is None else float(anchor_xy_m[1])
        anchor_z = 0.0
        anchor_source = "standalone_origin"

    robot_path: Path | None = None
    if robot_xml is not None:
        robot_path = Path(robot_xml).expanduser().resolve()
        if robot_path.is_symlink() or not robot_path.is_file():
            raise MujocoModelError(f"robot_xml is missing or is a symlink: {robot_path}")

    attached_field = False
    if resolved_asset is not None and robot_path is not None:
        spec = _load_spec(mujoco, robot_path, label="robot XML")
        _strip_embedded_field_scene(spec)
        field_spec = _load_spec(
            mujoco,
            resolved_asset.entrypoint_for(profile),
            label=f"field profile {profile!r}",
        )
        if not hasattr(spec, "attach"):
            raise MujocoModelError("this operation requires a MuJoCo release with MjSpec.attach")
        try:
            spec.copy_during_attach = True
            frame = spec.worldbody.add_frame(name="rmuc2026_field_frame")
            spec.attach(field_spec, frame=frame, prefix=FIELD_ATTACH_PREFIX)
        except (RuntimeError, ValueError) as exc:
            raise MujocoModelError(
                f"MjSpec could not attach the field to the robot: {exc}"
            ) from exc
        attached_field = True
    elif resolved_asset is not None:
        spec = _load_spec(
            mujoco,
            resolved_asset.entrypoint_for(profile),
            label=f"field profile {profile!r}",
        )
    elif robot_path is not None:
        spec = _load_spec(mujoco, robot_path, label="robot XML")
        if add_flat_floor:
            spec.worldbody.add_geom(
                name="exchange_floor",
                type=mujoco.mjtGeom.mjGEOM_PLANE,
                pos=[0.0, 0.0, 0.0],
                size=[5.0, 5.0, 0.1],
                friction=[1.0, 0.005, 0.0001],
                rgba=[0.86, 0.86, 0.82, 1.0],
            )
    else:
        spec = mujoco.MjSpec()
        spec.option.timestep = float(timestep_s)
        if add_flat_floor:
            spec.worldbody.add_geom(
                name="exchange_floor",
                type=mujoco.mjtGeom.mjGEOM_PLANE,
                pos=[0.0, 0.0, 0.0],
                size=[5.0, 5.0, 0.1],
                friction=[1.0, 0.005, 0.0001],
                rgba=[0.86, 0.86, 0.82, 1.0],
            )

    if slots is None:
        default_slot_pose = slot_pose_for_preset(
            slot_preset,
            (
                anchor_x,
                anchor_y,
                anchor_z + exchange_spec.default_slot_height_above_ground_m,
            ),
        )
        slot_entries: list[Mapping[str, Any]] = [
            {"name": "rmuc_exchange_slot_0", "pose": default_slot_pose}
        ]
    else:
        if not slots:
            raise ValueError("slots must contain at least one slot definition")
        slot_entries = list(slots)

    slot_records: list[dict[str, object]] = []
    seen_slots: set[str] = set()
    for index, entry in enumerate(slot_entries):
        slot_name = str(entry.get("name", f"rmuc_exchange_slot_{index}"))
        if slot_name in seen_slots:
            raise ValueError(f"duplicate exchange-slot name: {slot_name!r}")
        seen_slots.add(slot_name)
        raw_pose = entry.get("pose")
        if isinstance(raw_pose, ExchangePose):
            pose = raw_pose
        elif isinstance(raw_pose, Mapping):
            pose = ExchangePose(
                position_xyz_m=tuple(raw_pose["position_xyz_m"]),
                euler_xyz_deg=tuple(raw_pose.get("euler_xyz_deg", (0.0, 90.0, 0.0))),
            )
        else:
            raise ValueError(f"slots[{index}] requires 'pose' as ExchangePose or mapping")
        slot_records.append(
            add_exchange_slot(
                spec,
                name=slot_name,
                pose=pose,
                slot_spec=entry.get("slot_spec", exchange_spec.slot),
                friction=entry.get("friction"),
                contype=int(entry.get("contype", 1)),
                conaffinity=int(entry.get("conaffinity", 1)),
            )
        )

    if props is None:
        prop_h = exchange_spec.prop.overall_height_m
        first_slot_pose = slot_records[0]["pose"]
        assert isinstance(first_slot_pose, dict)
        slot_pos = first_slot_pose["position_xyz_m"]
        assert isinstance(slot_pos, list)
        prop_entries: list[dict[str, Any]] = []
        spacing = 0.16
        start_y = anchor_y - 0.5 * spacing * (unit_count - 1)
        for index in range(unit_count):
            px = float(slot_pos[0]) - 0.35
            py = start_y + index * spacing
            pz = anchor_z + prop_h / 2.0 + 0.005
            if resolved_asset is not None:
                try:
                    pz = float(
                        surface_at(resolved_asset, px, py, window_radius_m=0.05).height_m
                    ) + (prop_h / 2.0 + 0.005)
                except Exception:
                    px = anchor_x
                    py = anchor_y + (index - 0.5 * (unit_count - 1)) * spacing
                    pz = anchor_z + prop_h / 2.0 + 0.005
            prop_entries.append(
                {
                    "name": f"rmuc_energy_unit_{index}",
                    "center_xyz_m": (px, py, pz),
                    "quat": DEFAULT_QUAT,
                }
            )
    else:
        prop_entries = [dict(item) for item in props]

    prop_records = add_energy_units(
        spec,
        prop_entries,
        prop_spec=exchange_spec.prop,
        collision_mesh=prop_collision_mesh,
    )

    model = _compile_spec(spec, label="composed exchange scene")
    if resolved_asset is not None:
        hfield_name = f"{FIELD_ATTACH_PREFIX}{HFIELD_NAME}" if attached_field else HFIELD_NAME
        inject_exact_heightfield(model, resolved_asset, hfield_name=hfield_name)
        if friction_preset is not None:
            geom_name = (
                f"{FIELD_ATTACH_PREFIX}{FIELD_COLLISION_GEOM_NAME}"
                if attached_field
                else FIELD_COLLISION_GEOM_NAME
            )
            apply_friction_preset(model, friction_preset, geom_name=geom_name)

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    robot_hash = (
        hashlib.sha256(robot_path.read_bytes()).hexdigest() if robot_path is not None else None
    )
    metadata: dict[str, Any] = {
        "scenario_id": "exchange_basic",
        "season_spec_source": season_spec_source,
        "field_manifest_sha256": resolved_asset.manifest_sha256 if resolved_asset else None,
        "profile": profile if resolved_asset else "standalone",
        "robot_mjcf_sha256": robot_hash,
        "anchor_xyz_m": [anchor_x, anchor_y, anchor_z],
        "anchor_source": anchor_source,
        "timestep_s": float(model.opt.timestep),
        "slots": slot_records,
        "props": prop_records,
        "prop_spec": {
            "kind": exchange_spec.prop.kind,
            "overall_height_m": exchange_spec.prop.overall_height_m,
            "solid_end_diameter_m": exchange_spec.prop.solid_end_diameter_m,
            "open_end_diameter_m": exchange_spec.prop.open_end_diameter_m,
            "nominal_mass_kg": exchange_spec.prop.nominal_mass_kg,
            "mass_range_kg": list(exchange_spec.prop.mass_range_kg),
        },
        "claim_boundary": (
            "parametric 3D exchange-slot cavity and approximate energy-unit proxy; "
            "not official CAD collision or measured competition friction"
        ),
    }
    return model, data, metadata


def evaluate_prop_in_slot(
    model: Any,
    data: Any,
    *,
    prop_body: str,
    slot_body: str,
    slot_mouth_site: str,
    prop_height_m: float,
    cavity_inner_radius_m: float,
    criteria: ExchangeCriteria,
) -> PropSlotEvaluation:
    """Evaluate one prop's relative pose, velocity and contact against one slot."""

    mujoco = _mujoco()
    prop_body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prop_body))
    slot_body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, slot_body))
    site_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, slot_mouth_site))
    if prop_body_id < 0:
        raise MujocoModelError(f"unknown prop body {prop_body!r}")
    if slot_body_id < 0:
        raise MujocoModelError(f"unknown slot body {slot_body!r}")
    if site_id < 0:
        raise MujocoModelError(f"unknown slot mouth site {slot_mouth_site!r}")

    p_prop = np.asarray(data.xpos[prop_body_id], dtype=np.float64)
    r_prop = np.asarray(data.xmat[prop_body_id], dtype=np.float64).reshape(3, 3)
    p_mouth = np.asarray(data.site_xpos[site_id], dtype=np.float64)
    r_slot = np.asarray(data.site_xmat[site_id], dtype=np.float64).reshape(3, 3)

    local = r_slot.T @ (p_prop - p_mouth)
    center_depth_m = float(local[2])
    radial_offset_m = float(math.hypot(float(local[0]), float(local[1])))

    prop_axis = r_prop[:, 2]
    slot_axis = r_slot[:, 2]
    dot = float(np.dot(prop_axis, slot_axis))
    alignment = dot if criteria.require_solid_end_first else abs(dot)
    alignment = max(-1.0, min(1.0, alignment))
    axis_tilt_deg = float(math.degrees(math.acos(alignment)))
    leading_tip_depth_m = center_depth_m + 0.5 * float(prop_height_m) * abs(dot)

    jnt_id = int(model.body_jntadr[prop_body_id])
    if jnt_id >= 0 and int(model.jnt_type[jnt_id]) == int(mujoco.mjtJoint.mjJNT_FREE):
        dof_adr = int(model.jnt_dofadr[jnt_id])
        lin_speed = float(np.linalg.norm(data.qvel[dof_adr : dof_adr + 3]))
        ang_speed = float(np.linalg.norm(data.qvel[dof_adr + 3 : dof_adr + 6]))
    else:
        lin_speed = 0.0
        ang_speed = 0.0

    slot_contact_count = 0
    max_penetration_m = 0.0
    for index in range(int(data.ncon)):
        contact = data.contact[index]
        b1 = int(model.geom_bodyid[int(contact.geom1)])
        b2 = int(model.geom_bodyid[int(contact.geom2)])
        if (b1 == prop_body_id and b2 == slot_body_id) or (
            b2 == prop_body_id and b1 == slot_body_id
        ):
            slot_contact_count += 1
            if float(contact.dist) < 0.0:
                max_penetration_m = max(max_penetration_m, float(-contact.dist))

    approached = (
        -criteria.approach_front_distance_m <= center_depth_m <= criteria.max_center_depth_m
        and radial_offset_m <= criteria.approach_radius_m
    )
    entered = (
        leading_tip_depth_m > 0.0
        and center_depth_m <= criteria.max_center_depth_m
        and radial_offset_m <= float(cavity_inner_radius_m)
    )
    pose_seated = (
        criteria.min_center_depth_m <= center_depth_m <= criteria.max_center_depth_m
        and radial_offset_m <= criteria.max_radial_offset_m
        and axis_tilt_deg <= criteria.max_axis_tilt_deg
    )
    settled = (
        lin_speed <= criteria.max_linear_speed_mps and ang_speed <= criteria.max_angular_speed_rad_s
    )
    seated = pose_seated and settled

    return PropSlotEvaluation(
        prop_name=prop_body,
        slot_name=slot_body,
        center_depth_m=center_depth_m,
        leading_tip_depth_m=leading_tip_depth_m,
        radial_offset_m=radial_offset_m,
        axis_tilt_deg=axis_tilt_deg,
        linear_speed_mps=lin_speed,
        angular_speed_rad_s=ang_speed,
        slot_contact_count=slot_contact_count,
        max_penetration_m=max_penetration_m,
        approached=approached,
        entered=entered,
        pose_seated=pose_seated,
        settled=settled,
        seated=seated,
    )


class ExchangeSession:
    """Resettable MuJoCo exchange episode runner with insertion/hold judgement."""

    def __init__(
        self,
        asset: FieldAsset | str | Path | None = None,
        *,
        robot_xml: str | Path | None = None,
        controller: ControlCallback | str | None = None,
        slots: Sequence[Mapping[str, Any]] | None = None,
        props: Sequence[Mapping[str, Any]] | None = None,
        slot_preset: str = "horizontal",
        unit_count: int = 1,
        anchor_xy_m: tuple[float, float] | None = None,
        profile: str = DEFAULT_RUNTIME_PROFILE,
        friction_preset: str | None = None,
        season_spec: ExchangeSeasonSpec | None = None,
        prop_collision_mesh: str | Path | None = None,
        criteria: ExchangeCriteria | None = None,
        randomization: ExchangeRandomization | None = None,
        seed: int | None = None,
        mode: str = "policy",
    ) -> None:
        self.asset = (
            None
            if asset is None
            else (asset if isinstance(asset, FieldAsset) else FieldAsset.open(asset, verify=True))
        )
        self.model, self.data, self.scene_metadata = compose_exchange_scene(
            self.asset,
            robot_xml=robot_xml,
            slots=slots,
            props=props,
            slot_preset=slot_preset,
            unit_count=unit_count,
            anchor_xy_m=anchor_xy_m,
            profile=profile,
            friction_preset=friction_preset,
            season_spec=season_spec,
            prop_collision_mesh=prop_collision_mesh,
        )
        resolved_spec = season_spec or (
            self.asset.season.exchange_spec
            if self.asset is not None and self.asset.season.exchange_spec is not None
            else default_exchange_season_spec()
        )
        self.season_spec = resolved_spec
        self.criteria = criteria or ExchangeCriteria.from_season_spec(resolved_spec)
        self.randomization = randomization
        self.seed = seed
        self.mode = mode
        if isinstance(controller, str):
            self.controller: ControlCallback = load_controller(
                controller,
                self.model,
                self.data,
                mode=mode,
                field_asset=self.asset,
            )
        elif controller is None:
            self.controller = NoOpController()
        else:
            self.controller = controller

        self._qpos0 = np.array(self.data.qpos, dtype=np.float64, copy=True)
        self._qvel0 = np.array(self.data.qvel, dtype=np.float64, copy=True)
        self._base_body_pos = np.array(self.model.body_pos, dtype=np.float64, copy=True)
        self._base_body_quat = np.array(self.model.body_quat, dtype=np.float64, copy=True)
        self._base_body_mass = np.array(self.model.body_mass, dtype=np.float64, copy=True)
        self._base_geom_friction = np.array(self.model.geom_friction, dtype=np.float64, copy=True)

        self.step_count = 0
        self.recorder = TelemetryRecorder()
        self._hold_time_s: dict[tuple[str, str], float] = {}
        self._exchanged_pairs: set[tuple[str, str]] = set()
        self._max_depth_m: dict[tuple[str, str], float] = {}
        self._ever_approached = False
        self._ever_entered = False
        self._ever_seated = False
        self._last_evaluations: list[PropSlotEvaluation] = []
        self._init_tracking()

    def _init_tracking(self) -> None:
        self._hold_time_s = {}
        self._exchanged_pairs = set()
        self._max_depth_m = {}
        for prop in self.scene_metadata["props"]:
            for slot in self.scene_metadata["slots"]:
                pair = (str(prop["body_name"]), str(slot["body_name"]))
                self._hold_time_s[pair] = 0.0
                self._max_depth_m[pair] = -math.inf
        self._ever_approached = False
        self._ever_entered = False
        self._ever_seated = False
        self._last_evaluations = self.evaluate()

    @property
    def observation(self) -> np.ndarray:
        return np.concatenate((np.asarray(self.data.qpos), np.asarray(self.data.qvel))).copy()

    def evaluate(self) -> list[PropSlotEvaluation]:
        evaluations: list[PropSlotEvaluation] = []
        for prop in self.scene_metadata["props"]:
            prop_name = str(prop["body_name"])
            prop_height = float(prop["outer_height_m"])
            for slot in self.scene_metadata["slots"]:
                slot_name = str(slot["body_name"])
                mouth_site = str(slot["mouth_site_name"])
                inner_radius = float(slot["cavity_inner_diameter_m"]) / 2.0
                evaluations.append(
                    evaluate_prop_in_slot(
                        self.model,
                        self.data,
                        prop_body=prop_name,
                        slot_body=slot_name,
                        slot_mouth_site=mouth_site,
                        prop_height_m=prop_height,
                        cavity_inner_radius_m=inner_radius,
                        criteria=self.criteria,
                    )
                )
        return evaluations

    def reset(
        self,
        *,
        seed: int | None = None,
        randomize: bool = True,
    ) -> np.ndarray:
        mujoco = _mujoco()
        mujoco.mj_resetData(self.model, self.data)
        self.model.body_pos[:] = self._base_body_pos
        self.model.body_quat[:] = self._base_body_quat
        self.model.body_mass[:] = self._base_body_mass
        self.model.geom_friction[:] = self._base_geom_friction
        self.data.qpos[:] = self._qpos0
        self.data.qvel[:] = self._qvel0
        self.data.xfrc_applied[:] = 0.0
        self.data.time = 0.0

        active_seed = self.seed if seed is None else seed
        if randomize and self.randomization is not None:
            rng = np.random.default_rng(active_seed)
            rand = self.randomization
            for slot in self.scene_metadata["slots"]:
                slot_body = str(slot["body_name"])
                bid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, slot_body))
                delta_pos = np.array(
                    [
                        rng.uniform(-amp, amp) if amp > 0.0 else 0.0
                        for amp in rand.slot_position_noise_xyz_m
                    ],
                    dtype=np.float64,
                )
                self.model.body_pos[bid] = self._base_body_pos[bid] + delta_pos
                delta_euler = tuple(
                    rng.uniform(-amp, amp) if amp > 0.0 else 0.0
                    for amp in rand.slot_euler_noise_deg
                )
                if any(v != 0.0 for v in delta_euler):
                    delta_q = _euler_xyz_deg_to_quat_wxyz(delta_euler)
                    self.model.body_quat[bid] = _quat_mul_wxyz(delta_q, self._base_body_quat[bid])

            low_m, high_m = self.season_spec.prop.mass_range_kg
            for prop in self.scene_metadata["props"]:
                prop_body = str(prop["body_name"])
                bid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, prop_body))
                jnt_id = int(self.model.body_jntadr[bid])
                qadr = int(self.model.jnt_qposadr[jnt_id])
                dx = (
                    rng.uniform(-rand.prop_position_noise_xy_m[0], rand.prop_position_noise_xy_m[0])
                    if rand.prop_position_noise_xy_m[0] > 0.0
                    else 0.0
                )
                dy = (
                    rng.uniform(-rand.prop_position_noise_xy_m[1], rand.prop_position_noise_xy_m[1])
                    if rand.prop_position_noise_xy_m[1] > 0.0
                    else 0.0
                )
                self.data.qpos[qadr] = self._qpos0[qadr] + dx
                self.data.qpos[qadr + 1] = self._qpos0[qadr + 1] + dy
                if rand.prop_yaw_noise_deg > 0.0:
                    dyaw = rng.uniform(-rand.prop_yaw_noise_deg, rand.prop_yaw_noise_deg)
                    q_yaw = _euler_xyz_deg_to_quat_wxyz((0.0, 0.0, dyaw))
                    self.data.qpos[qadr + 3 : qadr + 7] = _quat_mul_wxyz(
                        q_yaw, self._qpos0[qadr + 3 : qadr + 7]
                    )
                mass_scale = float(rng.uniform(*rand.mass_scale_range))
                new_mass = max(low_m, min(high_m, float(self._base_body_mass[bid]) * mass_scale))
                self.model.body_mass[bid] = new_mass
                fric_scale = float(rng.uniform(*rand.friction_scale_range))
                geom_ids = np.flatnonzero(self.model.geom_bodyid == bid)
                self.model.geom_friction[geom_ids, 0] = (
                    self._base_geom_friction[geom_ids, 0] * fric_scale
                )

        if callable(getattr(self.controller, "set_seed", None)) and active_seed is not None:
            self.controller.set_seed(int(active_seed))
        if callable(getattr(self.controller, "reset", None)):
            self.controller.reset(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
        self.recorder = TelemetryRecorder()
        self._init_tracking()
        return self.observation

    def step(self, action: np.ndarray | Sequence[float] | None = None) -> StepResult:
        mujoco = _mujoco()
        if action is not None:
            values = np.asarray(action, dtype=np.float64).reshape(-1)
            if values.size != int(self.model.nu):
                raise ValueError(f"action has {values.size} values; model expects {self.model.nu}")
            self.data.ctrl[:] = values
        mujoco.mj_step(self.model, self.data)
        self.step_count += 1
        dt = float(self.model.opt.timestep)

        evaluations = self.evaluate()
        self._last_evaluations = evaluations
        for item in evaluations:
            pair = (item.prop_name, item.slot_name)
            self._max_depth_m[pair] = max(self._max_depth_m[pair], item.center_depth_m)
            if item.approached:
                self._ever_approached = True
            if item.entered:
                self._ever_entered = True
            if item.seated:
                self._ever_seated = True
                self._hold_time_s[pair] += dt
                if self._hold_time_s[pair] >= self.criteria.hold_duration_s:
                    self._exchanged_pairs.add(pair)
            elif pair not in self._exchanged_pairs:
                self._hold_time_s[pair] = 0.0

        warnings = {
            mujoco.mjtWarning(index).name: int(item.number)
            for index, item in enumerate(self.data.warning)
            if int(item.number)
        }
        finite = bool(np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all())
        exchanged_props = {prop for prop, _ in self._exchanged_pairs}
        prop_count = len(self.scene_metadata["props"])
        info = {
            "time_s": float(self.data.time),
            "contacts": int(self.data.ncon),
            "warnings": warnings,
            "finite": finite,
            "exchanged_count": len(exchanged_props),
            "any_exchanged": bool(exchanged_props),
            "all_exchanged": len(exchanged_props) == prop_count,
            "hold_time_s": {f"{p}@{s}": float(t) for (p, s), t in self._hold_time_s.items()},
            "evaluations": [item.to_dict() for item in evaluations],
        }
        return StepResult(self.observation, not finite, False, info)

    def task_outcome(self) -> str:
        if self._exchanged_pairs:
            return "EXCHANGED"
        if self._ever_seated:
            return "SEATED_NOT_HELD"
        if self._ever_entered:
            return "ENTERED_NOT_SEATED"
        if self._ever_approached:
            return "APPROACHED_ONLY"
        return "NOT_INSERTED"

    def run(
        self,
        steps: int,
        *,
        controller: ControlCallback | None = None,
        stop_on_all_exchanged: bool = False,
        record_telemetry: bool = False,
    ) -> dict[str, Any]:
        if steps < 0:
            raise ValueError("steps must be non-negative")
        active_controller = self.controller if controller is None else controller
        started = time.perf_counter()
        last_result: StepResult | None = None
        for step in range(steps):
            if active_controller is not None:
                active_controller(self.model, self.data, step=step, mode=self.mode)
            last_result = self.step()
            if record_telemetry:
                self.recorder.record(
                    self.model, self.data, step=step, elapsed_s=time.perf_counter() - started
                )
            if last_result.terminated:
                break
            if stop_on_all_exchanged and last_result.info["all_exchanged"]:
                break
        elapsed = time.perf_counter() - started
        executed_steps = self.step_count
        warnings = last_result.info["warnings"] if last_result is not None else {}
        finite = bool(last_result.info["finite"]) if last_result is not None else True
        exchanged_props = sorted({prop for prop, _ in self._exchanged_pairs})
        return {
            "scenario_id": "exchange_basic",
            "physics_status": "PASS" if finite and not warnings else "FAIL",
            "task_outcome": self.task_outcome(),
            "exchanged": bool(exchanged_props),
            "exchanged_props": exchanged_props,
            "exchanged_count": len(exchanged_props),
            "prop_count": len(self.scene_metadata["props"]),
            "steps": executed_steps,
            "sim_time_s": float(self.data.time),
            "steps_per_second": float(executed_steps / elapsed)
            if executed_steps and elapsed > 0.0
            else None,
            "finite": finite,
            "warnings": warnings,
            "max_center_depth_m": {
                f"{p}@{s}": (None if not math.isfinite(v) else float(v))
                for (p, s), v in self._max_depth_m.items()
            },
            "hold_time_s": {f"{p}@{s}": float(t) for (p, s), t in self._hold_time_s.items()},
            "final_evaluations": [item.to_dict() for item in self._last_evaluations],
            "criteria": self.criteria.to_dict(),
            "scene": self.scene_metadata,
        }


def _run_cavity_trial(
    *,
    trial_id: str,
    asset: FieldAsset | None,
    profile: str,
    slot_pose: ExchangePose,
    prop_center_xyz_m: tuple[float, float, float],
    prop_quat_wxyz: tuple[float, float, float, float],
    expect_exchanged: bool,
    steps: int,
    season_spec: ExchangeSeasonSpec,
    criteria: ExchangeCriteria,
    anchor_xy_m: tuple[float, float] | None,
    axial_push_force_n: float = 0.0,
    push_steps: int = 0,
    compensate_gravity_during_push: bool = False,
) -> dict[str, Any]:
    mujoco = _mujoco()
    session = ExchangeSession(
        asset,
        slots=[{"name": "check_slot", "pose": slot_pose}],
        props=[
            {
                "name": "check_unit",
                "center_xyz_m": prop_center_xyz_m,
                "quat": prop_quat_wxyz,
            }
        ],
        anchor_xy_m=anchor_xy_m,
        profile=profile,
        season_spec=season_spec,
        criteria=criteria,
    )
    prop_body_id = int(mujoco.mj_name2id(session.model, mujoco.mjtObj.mjOBJ_BODY, "check_unit"))
    axis = np.asarray(slot_pose.insertion_axis_world, dtype=np.float64)
    mass = float(session.model.body_mass[prop_body_id])
    gravity = np.asarray(session.model.opt.gravity, dtype=np.float64)

    def push_controller(model: Any, data: Any, *, step: int, mode: str) -> None:
        del model, mode
        if step < push_steps and axial_push_force_n != 0.0:
            force = axial_push_force_n * axis
            if compensate_gravity_during_push:
                force = force - mass * gravity
            data.xfrc_applied[prop_body_id, :3] = force
            data.xfrc_applied[prop_body_id, 3:] = 0.0
        else:
            data.xfrc_applied[prop_body_id, :] = 0.0

    report = session.run(
        steps,
        controller=push_controller if push_steps > 0 else None,
        stop_on_all_exchanged=False,
    )
    final_eval = report["final_evaluations"][0]
    physics_ok = report["physics_status"] == "PASS"
    expectation_ok = bool(report["exchanged"]) == bool(expect_exchanged)
    return {
        "trial_id": trial_id,
        "profile": profile,
        "status": "PASS" if physics_ok and expectation_ok else "FAIL",
        "physics_status": report["physics_status"],
        "expected_exchanged": bool(expect_exchanged),
        "actual_exchanged": bool(report["exchanged"]),
        "task_outcome": report["task_outcome"],
        "steps": report["steps"],
        "sim_time_s": report["sim_time_s"],
        "warnings": report["warnings"],
        "final_evaluation": final_eval,
        "hold_time_s": report["hold_time_s"]["check_unit@check_slot"],
    }


def run_exchange_check(
    asset: FieldAsset | str | Path | None = None,
    *,
    anchor_xy_m: tuple[float, float] | None = None,
    profiles: Sequence[str] | None = None,
    season_spec: ExchangeSeasonSpec | None = None,
    output: str | Path | None = None,
) -> dict[str, Any]:
    """Run deterministic 3D exchange-cavity physics checks.

    Verifies four physical properties on the parametric 3D cavity:
      1. aligned_drop_in: aligned vertical drop seats inside cavity and holds;
      2. chamfer_offset_drop_in: 15 mm radial offset is guided in by the chamfer;
      3. rim_block_rejection: off-mouth drop is blocked from false insertion;
      4. horizontal_push_in: axial insertion into a horizontal slot seats & holds.
    """

    resolved_asset = (
        None
        if asset is None
        else (asset if isinstance(asset, FieldAsset) else FieldAsset.open(asset, verify=True))
    )
    if resolved_asset is not None and not resolved_asset.hashes_verified:
        raise MujocoModelError("exchange-check requires a hash-verified field pack")

    exchange_spec = season_spec or (
        resolved_asset.season.exchange_spec
        if resolved_asset is not None and resolved_asset.season.exchange_spec is not None
        else default_exchange_season_spec()
    )
    criteria = ExchangeCriteria.from_season_spec(exchange_spec)

    if resolved_asset is not None:
        selected_profiles = list(profiles) if profiles is not None else [DEFAULT_RUNTIME_PROFILE]
        for profile in selected_profiles:
            if profile not in resolved_asset.available_runtime_profiles:
                raise ValueError(f"profile {profile!r} is not available in pack")
        anchor_x, anchor_y, anchor_z, anchor_source = _select_field_anchor(
            resolved_asset, anchor_xy_m
        )
    else:
        selected_profiles = ["standalone"]
        anchor_x = 0.0 if anchor_xy_m is None else float(anchor_xy_m[0])
        anchor_y = 0.0 if anchor_xy_m is None else float(anchor_xy_m[1])
        anchor_z = 0.0
        anchor_source = "standalone_origin"

    slot_z = anchor_z + exchange_spec.default_slot_height_above_ground_m
    vertical_pose = slot_pose_for_preset("vertical_top", (anchor_x, anchor_y, slot_z))
    horizontal_pose = slot_pose_for_preset("horizontal", (anchor_x, anchor_y, slot_z))
    prop_half_h = exchange_spec.prop.overall_height_m / 2.0
    horiz_quat = _euler_xyz_deg_to_quat_wxyz((0.0, 90.0, 0.0))

    trials: list[dict[str, Any]] = []
    for profile in selected_profiles:
        trials.append(
            _run_cavity_trial(
                trial_id="aligned_drop_in",
                asset=resolved_asset,
                profile=profile,
                slot_pose=vertical_pose,
                prop_center_xyz_m=(anchor_x, anchor_y, slot_z + prop_half_h + 0.04),
                prop_quat_wxyz=DEFAULT_QUAT,
                expect_exchanged=True,
                steps=1000,
                season_spec=exchange_spec,
                criteria=criteria,
                anchor_xy_m=(anchor_x, anchor_y),
            )
        )
        trials.append(
            _run_cavity_trial(
                trial_id="chamfer_offset_drop_in",
                asset=resolved_asset,
                profile=profile,
                slot_pose=vertical_pose,
                prop_center_xyz_m=(anchor_x + 0.015, anchor_y, slot_z + prop_half_h + 0.04),
                prop_quat_wxyz=DEFAULT_QUAT,
                expect_exchanged=True,
                steps=1200,
                season_spec=exchange_spec,
                criteria=criteria,
                anchor_xy_m=(anchor_x, anchor_y),
            )
        )
        trials.append(
            _run_cavity_trial(
                trial_id="rim_block_rejection",
                asset=resolved_asset,
                profile=profile,
                slot_pose=vertical_pose,
                prop_center_xyz_m=(anchor_x + 0.095, anchor_y, slot_z + prop_half_h + 0.04),
                prop_quat_wxyz=DEFAULT_QUAT,
                expect_exchanged=False,
                steps=800,
                season_spec=exchange_spec,
                criteria=criteria,
                anchor_xy_m=(anchor_x, anchor_y),
            )
        )
        trials.append(
            _run_cavity_trial(
                trial_id="horizontal_push_in",
                asset=resolved_asset,
                profile=profile,
                slot_pose=horizontal_pose,
                prop_center_xyz_m=(anchor_x - prop_half_h - 0.03, anchor_y, slot_z),
                prop_quat_wxyz=horiz_quat,
                expect_exchanged=True,
                steps=1000,
                season_spec=exchange_spec,
                criteria=criteria,
                anchor_xy_m=(anchor_x, anchor_y),
                axial_push_force_n=2.5,
                push_steps=260,
                compensate_gravity_during_push=True,
            )
        )

    passed = all(trial["status"] == "PASS" for trial in trials)
    report: dict[str, Any] = {
        "artifact_type": EXCHANGE_CHECK_ARTIFACT_TYPE,
        "status": "PASS" if passed else "FAIL",
        "season": resolved_asset.season.id if resolved_asset is not None else "standalone",
        "field_manifest_sha256": (
            resolved_asset.manifest_sha256 if resolved_asset is not None else None
        ),
        "profiles": selected_profiles,
        "anchor_xyz_m": [anchor_x, anchor_y, anchor_z],
        "anchor_source": anchor_source,
        "criteria": criteria.to_dict(),
        "trials": trials,
        "summary": {
            "total_trials": len(trials),
            "passed_trials": sum(1 for item in trials if item["status"] == "PASS"),
            "failed_trials": sum(1 for item in trials if item["status"] != "PASS"),
        },
        "claim_boundary": (
            "parametric 3D exchange-cavity proxy and rulebook-envelope energy-unit "
            "dynamics only; does not validate official CAD slot geometry or robot grasping"
        ),
    }

    if output is not None:
        destination = Path(output).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    return report


__all__ = [
    "EXCHANGE_CHECK_ARTIFACT_TYPE",
    "SLOT_PRESET_EULER_DEG",
    "ExchangeCriteria",
    "ExchangePose",
    "ExchangeRandomization",
    "ExchangeSession",
    "PropSlotEvaluation",
    "add_exchange_slot",
    "compose_exchange_scene",
    "default_exchange_season_spec",
    "evaluate_prop_in_slot",
    "run_exchange_check",
    "slot_pose_for_preset",
]
