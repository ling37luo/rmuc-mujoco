"""Optional dynamic collision proxy for the rulebook's movable energy unit.

The official drawing fixes the outer envelope and approximate mass, but not
the complete collision mesh or friction.  This primitive approximation is
therefore opt-in and is never silently installed into a runtime field pack.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import MujocoModelError
from .manifest import FieldAsset
from .mjcf import HFIELD_NAME, inject_exact_heightfield
from .query import surface_at
from .seasons import RMUC2026, ExchangePropSpec


RULEBOOK_VERSION = "V2.0.0"
RULEBOOK_SHA256 = "59d65aac5bac75fd6bbab157e224eb936b49cd2b9d60381fbe196fad635b473a"
RULEBOOK_PDF_PAGE = 64
OVERALL_HEIGHT_M = 0.150
SOLID_END_DIAMETER_M = 0.095
OPEN_END_DIAMETER_M = 0.080
NOMINAL_MASS_KG = 0.400
MASS_RANGE_KG = (0.350, 0.450)
DEFAULT_FRICTION = (1.0, 0.005, 0.0001)
DEFAULT_QUAT = (1.0, 0.0, 0.0, 0.0)


def default_energy_unit_spec() -> ExchangePropSpec:
    """Return the default RMUC 2026 energy-unit specification."""

    assert RMUC2026.exchange_spec is not None
    return RMUC2026.exchange_spec.prop


def _finite_triplet(values: Sequence[float], *, label: str) -> tuple[float, float, float]:
    if len(values) != 3 or any(not math.isfinite(float(value)) for value in values):
        raise ValueError(f"{label} must contain three finite numbers")
    return (float(values[0]), float(values[1]), float(values[2]))


def _normalized_quat(
    values: Sequence[float], *, label: str = "quat"
) -> tuple[float, float, float, float]:
    if len(values) != 4 or any(not math.isfinite(float(value)) for value in values):
        raise ValueError(f"{label} must contain four finite numbers (w, x, y, z)")
    w, x, y, z = (float(value) for value in values)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 1.0e-12:
        raise ValueError(f"{label} must be non-zero")
    return (w / norm, x / norm, y / norm, z / norm)


def _validate_name(name: str, *, label: str = "energy-unit") -> None:
    if not isinstance(name, str) or not name or "/" in name or any(c.isspace() for c in name):
        raise ValueError(f"{label} name must be nonempty and contain no whitespace or slash")


def add_energy_unit(
    spec: Any,
    *,
    name: str,
    center_xyz_m: tuple[float, float, float],
    quat: tuple[float, float, float, float] = DEFAULT_QUAT,
    mass_kg: float | None = None,
    friction: tuple[float, float, float] | None = None,
    collision_mesh: str | Path | None = None,
    prop_spec: ExchangePropSpec | None = None,
) -> dict[str, object]:
    """Add a free, asymmetric energy-unit proxy to a caller-owned MjSpec.

    The default 95/80 mm ends and 150 mm overall height follow RMUC 2026
    rulebook Figure 4-39.  The twelve lower rim sectors and six ribs are a
    collision approximation; they preserve a central opening but are not a
    detailed gripper model.  Callers with a local CAD collision mesh may pass
    ``collision_mesh`` to replace the primitive geoms on this free body.
    """

    prop = prop_spec or default_energy_unit_spec()
    resolved_mass = prop.nominal_mass_kg if mass_kg is None else float(mass_kg)
    resolved_friction = prop.default_friction if friction is None else friction

    _validate_name(name)
    center = _finite_triplet(center_xyz_m, label="center_xyz_m")
    orientation = _normalized_quat(quat, label="quat")
    contact_friction = _finite_triplet(resolved_friction, label="friction")
    if (
        not math.isfinite(resolved_mass)
        or not prop.mass_range_kg[0] <= resolved_mass <= prop.mass_range_kg[1]
    ):
        raise ValueError(
            f"energy-unit mass is outside the {prop.mass_range_kg[0]:.3f}..{prop.mass_range_kg[1]:.3f} kg range"
        )
    if any(value <= 0.0 for value in contact_friction):
        raise ValueError("energy-unit friction values must be positive")
    if not hasattr(spec, "worldbody"):
        raise ValueError("spec must be a MuJoCo MjSpec")

    mesh_path: Path | None = None
    if collision_mesh is not None:
        candidate = Path(collision_mesh).expanduser().resolve()
        if candidate.is_symlink() or not candidate.is_file():
            raise ValueError(f"collision_mesh is missing or is a symlink: {candidate}")
        mesh_path = candidate

    import mujoco

    body = spec.worldbody.add_body(name=name, pos=list(center), quat=list(orientation))
    body.add_freejoint(name=f"{name}_free")

    if mesh_path is not None:
        mesh_name = f"{name}_collision_mesh"
        spec.add_mesh(name=mesh_name, file=str(mesh_path))
        body.add_geom(
            name=f"{name}_mesh",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh_name,
            mass=resolved_mass,
            friction=contact_friction,
            rgba=[0.83, 0.78, 0.63, 1.0],
        )
        physical_geoms = 1
        geometry_source = "user_supplied_collision_mesh"
        claim_boundary = (
            "user-supplied collision mesh with rulebook mass bounds; friction is not official"
        )
    else:
        half_h = prop.overall_height_m / 2.0
        solid_half_h = min(0.015, prop.overall_height_m * 0.10)
        solid_z = half_h - solid_half_h
        body.add_geom(
            name=f"{name}_solid_end",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[0.0, 0.0, solid_z],
            size=[prop.solid_end_diameter_m / 2.0, solid_half_h],
            mass=resolved_mass * 0.45,
            friction=contact_friction,
            rgba=[0.38, 0.40, 0.42, 1.0],
        )
        open_half_h = min(0.0125, prop.overall_height_m * (0.0125 / 0.150))
        open_z = -half_h + open_half_h
        open_radial_half = 0.005 * (prop.open_end_diameter_m / OPEN_END_DIAMETER_M)
        open_ring_r = (prop.open_end_diameter_m / 2.0) - open_radial_half
        open_tangential_half = 0.009 * (prop.open_end_diameter_m / OPEN_END_DIAMETER_M)
        for index in range(12):
            angle = math.tau * index / 12.0
            body.add_geom(
                name=f"{name}_open_end_{index}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[open_ring_r * math.cos(angle), open_ring_r * math.sin(angle), open_z],
                quat=[math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0)],
                size=[open_radial_half, open_tangential_half, open_half_h],
                mass=resolved_mass * 0.25 / 12.0,
                friction=contact_friction,
                rgba=[0.38, 0.40, 0.42, 1.0],
            )
        rib_top = solid_z - solid_half_h
        rib_bottom = open_z + open_half_h
        rib_half_h = max(0.005, (rib_top - rib_bottom) / 2.0)
        rib_z = (rib_top + rib_bottom) / 2.0
        rib_r = 0.031 * (prop.open_end_diameter_m / OPEN_END_DIAMETER_M)
        rib_radius = 0.0045 * (prop.open_end_diameter_m / OPEN_END_DIAMETER_M)
        for index in range(6):
            angle = math.tau * index / 6.0
            body.add_geom(
                name=f"{name}_rib_{index}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[rib_r * math.cos(angle), rib_r * math.sin(angle), rib_z],
                size=[rib_radius, rib_half_h],
                mass=resolved_mass * 0.30 / 6.0,
                friction=contact_friction,
                rgba=[0.83, 0.78, 0.63, 1.0],
            )
        physical_geoms = 19
        geometry_source = "primitive_envelope_proxy"
        claim_boundary = (
            "outer envelope and nominal mass only; rim sectors/ribs and friction are proxies"
        )

    return {
        "status": "OPTIONAL_APPROXIMATE_DYNAMIC_PROXY",
        "body_name": name,
        "freejoint_name": f"{name}_free",
        "prop_kind": prop.kind,
        "geometry_source": geometry_source,
        "rulebook_version": prop.rulebook_version,
        "rulebook_sha256": prop.rulebook_sha256,
        "rulebook_pdf_page": prop.rulebook_pdf_page,
        "rulebook_figure": prop.rulebook_figure,
        "mass_kg": resolved_mass,
        "outer_height_m": prop.overall_height_m,
        "solid_end_diameter_m": prop.solid_end_diameter_m,
        "open_end_diameter_m": prop.open_end_diameter_m,
        "initial_center_xyz_m": list(center),
        "initial_quat_wxyz": list(orientation),
        "friction": list(contact_friction),
        "friction_is_official": False,
        "physical_geoms": physical_geoms,
        "gripper_clearance_validated": False,
        "claim_boundary": claim_boundary,
    }


def add_energy_units(
    spec: Any,
    placements: Sequence[Mapping[str, Any]],
    *,
    name_prefix: str = "rmuc2026_energy_unit",
    prop_spec: ExchangePropSpec | None = None,
    collision_mesh: str | Path | None = None,
) -> list[dict[str, object]]:
    """Add multiple movable energy units to one MjSpec with unique names."""

    _validate_name(name_prefix, label="name_prefix")
    if not placements:
        raise ValueError("placements must contain at least one entry")
    records: list[dict[str, object]] = []
    seen_names: set[str] = set()
    for index, item in enumerate(placements):
        if "center_xyz_m" not in item:
            raise ValueError(f"placement[{index}] requires 'center_xyz_m'")
        unit_name = str(item.get("name", f"{name_prefix}_{index}"))
        if unit_name in seen_names:
            raise ValueError(f"duplicate energy-unit name: {unit_name!r}")
        seen_names.add(unit_name)
        record = add_energy_unit(
            spec,
            name=unit_name,
            center_xyz_m=tuple(item["center_xyz_m"]),
            quat=tuple(item.get("quat", DEFAULT_QUAT)),
            mass_kg=item.get("mass_kg"),
            friction=item.get("friction"),
            collision_mesh=item.get("collision_mesh", collision_mesh),
            prop_spec=item.get("prop_spec", prop_spec),
        )
        records.append(record)
    return records


def load_field_with_energy_unit(
    asset: FieldAsset,
    *,
    x_m: float,
    y_m: float,
    name: str = "rmuc2026_energy_unit",
    drop_clearance_m: float = 0.05,
    profile: str = "collision_only",
    prop_spec: ExchangePropSpec | None = None,
) -> tuple[Any, Any, dict[str, object]]:
    """Make a separate local field scene with one unit above screened flat terrain.

    The returned scene is not a runtime pack and does not rewrite its assets.
    This heightfield-only placement check does not establish free grasp space.
    """

    if not asset.hashes_verified:
        raise MujocoModelError("energy-unit placement requires a hash-verified field pack")
    if not math.isfinite(drop_clearance_m) or not 0.0 <= drop_clearance_m <= 0.5:
        raise ValueError("drop_clearance_m must be between 0 and 0.5 m")
    surface = surface_at(asset, x_m, y_m, window_radius_m=0.06)
    if surface.maximum_window_slope_deg > 5.0 or surface.local_relief_upper_bound_m > 0.01:
        raise MujocoModelError("energy-unit test pose needs locally flat 12 cm terrain")

    prop = prop_spec or (
        asset.season.exchange_spec.prop
        if asset.season.exchange_spec is not None
        else default_energy_unit_spec()
    )

    import mujoco

    spec = mujoco.MjSpec.from_file(str(asset.entrypoint_for(profile)))
    center = (
        float(x_m),
        float(y_m),
        surface.height_m + (prop.overall_height_m / 2.0) + drop_clearance_m,
    )
    record = add_energy_unit(spec, name=name, center_xyz_m=center, prop_spec=prop)
    try:
        model = spec.compile()
    except (RuntimeError, ValueError) as exc:
        raise MujocoModelError(f"energy-unit field scene could not compile: {exc}") from exc
    inject_exact_heightfield(model, asset, hfield_name=HFIELD_NAME)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    record["field_manifest_sha256"] = asset.manifest_sha256
    record["initial_center_xyz_m"] = list(center)
    record["placement_source"] = "screened_single_heightfield_not_multilevel_verified"
    return model, data, record
