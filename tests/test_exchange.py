"""Synthetic physics, composition and CLI tests for 3D exchange simulation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from rmuc_mujoco import (
    ExchangeCriteria,
    ExchangePose,
    ExchangeRandomization,
    ExchangeSession,
    FieldAsset,
    add_energy_unit,
    add_energy_units,
    add_exchange_slot,
    compose_exchange_scene,
    default_exchange_season_spec,
    run_exchange_check,
    slot_pose_for_preset,
)
from rmuc_mujoco.cli import main
from rmuc_mujoco.seasons import (
    EXCHANGE,
    RMUC2026,
    RMUC2027,
    ExchangePropSpec,
    ExchangeSeasonSpec,
    ExchangeSlotSpec,
)


def _synthetic_robot_xml(path: Path) -> Path:
    path.write_text(
        """<mujoco model="synthetic_exchange_robot">
  <option timestep="0.002"/>
  <worldbody>
    <body name="robot_base" pos="-0.8 0 0.25">
      <freejoint name="robot_free"/>
      <geom name="robot_chassis" type="box" size="0.12 0.12 0.08" mass="5.0"/>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )
    return path


def _synthetic_prop_mesh(path: Path) -> Path:
    # Small closed octohedron-like prism inside the 95 x 150 mm envelope.
    path.write_text(
        "\n".join(
            [
                "o prop_mesh",
                "v -0.04 -0.04 -0.075",
                "v  0.04 -0.04 -0.075",
                "v  0.04  0.04 -0.075",
                "v -0.04  0.04 -0.075",
                "v -0.04 -0.04  0.075",
                "v  0.04 -0.04  0.075",
                "v  0.04  0.04  0.075",
                "v -0.04  0.04  0.075",
                "f 1 3 2",
                "f 1 4 3",
                "f 5 6 7",
                "f 5 7 8",
                "f 1 2 6",
                "f 1 6 5",
                "f 2 3 7",
                "f 2 7 6",
                "f 3 4 8",
                "f 3 8 7",
                "f 4 1 5",
                "f 4 5 8",
                "",
            ]
        ),
        encoding="ascii",
    )
    return path


def test_exchange_slot_builds_hollow_convex_cavity_and_sites() -> None:
    spec = mujoco.MjSpec()
    pose = slot_pose_for_preset("horizontal", (1.0, 2.0, 0.5))
    record = add_exchange_slot(spec, name="slot_a", pose=pose)
    model = spec.compile()

    assert record["status"] == "OPTIONAL_PARAMETRIC_3D_CAVITY_PROXY"
    assert record["friction_is_official"] is False
    # 16 cavity staves + 16 chamfer plates + 1 backstop cylinder = 33 geoms.
    assert record["physical_geoms"] == 33
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "slot_a") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "slot_a_mouth") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "slot_a_target") >= 0
    assert np.allclose(pose.insertion_axis_world, (1.0, 0.0, 0.0), atol=1e-6)


def test_invalid_exchange_slot_inputs_do_not_mutate_spec() -> None:
    spec = mujoco.MjSpec()
    before = spec.compile().nbody
    pose = ExchangePose((0.0, 0.0, 0.5))
    with pytest.raises(ValueError):
        add_exchange_slot(spec, name="bad name", pose=pose)
    with pytest.raises(ValueError):
        add_exchange_slot(spec, name="slot", pose=pose, friction=(0.0, 0.005, 0.0001))
    with pytest.raises(ValueError):
        add_exchange_slot(
            spec,
            name="slot",
            pose=pose,
            slot_spec=ExchangeSlotSpec(
                slot_kind="bad",
                cavity_inner_diameter_m=0.11,
                cavity_depth_m=0.14,
                ring_segments=3,
            ),
        )
    assert spec.compile().nbody == before


def test_energy_unit_supports_custom_mesh_quat_and_multi_spawn(tmp_path: Path) -> None:
    mesh_file = _synthetic_prop_mesh(tmp_path / "custom_unit.obj")
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1])

    custom = add_energy_unit(
        spec,
        name="mesh_unit",
        center_xyz_m=(0.0, 0.0, 0.2),
        quat=(math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0),
        collision_mesh=mesh_file,
    )
    assert custom["geometry_source"] == "user_supplied_collision_mesh"
    assert custom["physical_geoms"] == 1

    batch = add_energy_units(
        spec,
        [
            {"center_xyz_m": (0.3, -0.2, 0.2)},
            {"center_xyz_m": (0.3, 0.2, 0.2), "mass_kg": 0.42},
        ],
        name_prefix="extra_unit",
    )
    assert [item["body_name"] for item in batch] == ["extra_unit_0", "extra_unit_1"]

    model = spec.compile()
    data = mujoco.MjData(model)
    for _ in range(100):
        mujoco.mj_step(model, data)
    assert np.isfinite(data.qpos).all()
    assert all(w.number == 0 for w in data.warning)


def test_compose_exchange_scene_with_field_robot_and_multiple_units(
    field_asset_dir: Path, tmp_path: Path
) -> None:
    robot = _synthetic_robot_xml(tmp_path / "robot.xml")
    model, data, meta = compose_exchange_scene(
        field_asset_dir,
        robot_xml=robot,
        slot_preset="tilted_up",
        unit_count=2,
        anchor_xy_m=(0.0, 0.0),
        profile="collision_only",
    )
    assert meta["season_spec_source"] == "season:rmuc2026"
    assert meta["field_manifest_sha256"]
    assert meta["robot_mjcf_sha256"]
    assert len(meta["slots"]) == 1
    assert len(meta["props"]) == 2
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_base") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rmuc_exchange_slot_0") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rmuc_energy_unit_1") >= 0
    for _ in range(50):
        mujoco.mj_step(model, data)
    assert np.isfinite(data.qpos).all()
    assert all(w.number == 0 for w in data.warning)


def test_season_extension_allows_custom_2027_exchange_spec(
    field_asset_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert RMUC2026.has(EXCHANGE)
    assert RMUC2026.exchange_spec is not None
    assert not RMUC2027.has(EXCHANGE)
    assert RMUC2027.exchange_spec is None

    custom_2027 = ExchangeSeasonSpec(
        prop=ExchangePropSpec(
            kind="rmuc2027_custom_prop",
            rulebook_version="V1.0.0",
            rulebook_sha256="0" * 64,
            rulebook_pdf_page=1,
            rulebook_figure="custom",
            overall_height_m=0.160,
            solid_end_diameter_m=0.100,
            open_end_diameter_m=0.085,
            nominal_mass_kg=0.450,
            mass_range_kg=(0.400, 0.500),
        ),
        slot=ExchangeSlotSpec(
            slot_kind="rmuc2027_custom_cavity",
            cavity_inner_diameter_m=0.118,
            cavity_depth_m=0.150,
        ),
    )
    monkeypatch.setattr(FieldAsset, "season", property(lambda _self: RMUC2027))
    _, _, meta = compose_exchange_scene(
        field_asset_dir,
        profile="collision_only",
        anchor_xy_m=(0.0, 0.0),
        season_spec=custom_2027,
    )
    assert meta["season_spec_source"] == "caller_override"
    assert meta["prop_spec"]["kind"] == "rmuc2027_custom_prop"
    assert meta["slots"][0]["cavity_inner_diameter_m"] == pytest.approx(0.118)


def test_exchange_session_detects_orientation_requirement() -> None:
    spec = default_exchange_season_spec()
    slot_pose = slot_pose_for_preset("vertical_top", (0.0, 0.0, 0.45))
    # Default upright prop has local +Z (solid end) pointing +Z_world, while
    # vertical_top slot has +Z_slot pointing -Z_world -> solid end enters LAST.
    strict_criteria = ExchangeCriteria.from_season_spec(spec)
    strict_criteria = ExchangeCriteria(
        min_center_depth_m=strict_criteria.min_center_depth_m,
        max_center_depth_m=strict_criteria.max_center_depth_m,
        max_radial_offset_m=strict_criteria.max_radial_offset_m,
        max_axis_tilt_deg=strict_criteria.max_axis_tilt_deg,
        hold_duration_s=0.3,
        require_solid_end_first=True,
    )
    session = ExchangeSession(
        slots=[{"name": "slot_v", "pose": slot_pose}],
        props=[{"name": "unit_u", "center_xyz_m": (0.0, 0.0, 0.45 + 0.075 + 0.03)}],
        criteria=strict_criteria,
    )
    report = session.run(800)
    assert report["physics_status"] == "PASS"
    assert report["exchanged"] is False
    assert report["final_evaluations"][0]["axis_tilt_deg"] > 170.0


def test_exchange_session_randomization_is_deterministic_and_bounded() -> None:
    rand = ExchangeRandomization(
        slot_position_noise_xyz_m=(0.02, 0.02, 0.01),
        slot_euler_noise_deg=(0.0, 5.0, 10.0),
        prop_position_noise_xy_m=(0.03, 0.03),
        prop_yaw_noise_deg=30.0,
        mass_scale_range=(0.8, 1.25),
        friction_scale_range=(0.7, 1.3),
    )
    session = ExchangeSession(randomization=rand, seed=7)
    obs_a = session.reset(seed=123)
    slot_id = mujoco.mj_name2id(session.model, mujoco.mjtObj.mjOBJ_BODY, "rmuc_exchange_slot_0")
    prop_id = mujoco.mj_name2id(session.model, mujoco.mjtObj.mjOBJ_BODY, "rmuc_energy_unit_0")
    slot_pos_a = session.model.body_pos[slot_id].copy()
    prop_mass_a = float(session.model.body_mass[prop_id])

    obs_b = session.reset(seed=123)
    assert np.allclose(obs_a, obs_b)
    assert np.allclose(slot_pos_a, session.model.body_pos[slot_id])
    assert prop_mass_a == pytest.approx(float(session.model.body_mass[prop_id]))

    low_m, high_m = session.season_spec.prop.mass_range_kg
    assert low_m <= prop_mass_a <= high_m

    obs_c = session.reset(seed=456)
    assert not np.allclose(obs_a, obs_c)
    assert not np.allclose(slot_pos_a, session.model.body_pos[slot_id])


def test_run_exchange_check_passes_standalone_and_on_synthetic_pack(
    field_asset_dir: Path, tmp_path: Path
) -> None:
    out_file = tmp_path / "exchange_check.json"
    report = run_exchange_check(
        field_asset_dir,
        anchor_xy_m=(0.0, 0.0),
        profiles=["full", "collision_only"],
        output=out_file,
    )
    assert report["status"] == "PASS"
    assert report["summary"]["total_trials"] == 8
    assert report["summary"]["failed_trials"] == 0
    assert out_file.is_file()
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["status"] == "PASS"
    by_id = {(t["profile"], t["trial_id"]): t for t in saved["trials"]}
    assert by_id[("collision_only", "aligned_drop_in")]["actual_exchanged"] is True
    assert by_id[("collision_only", "chamfer_offset_drop_in")]["actual_exchanged"] is True
    assert by_id[("collision_only", "rim_block_rejection")]["actual_exchanged"] is False
    assert by_id[("collision_only", "horizontal_push_in")]["actual_exchanged"] is True


def test_exchange_cli_commands_run_cleanly(
    field_asset_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_check = tmp_path / "check.json"
    assert (
        main(
            [
                "exchange-check",
                str(field_asset_dir),
                "--x",
                "0.0",
                "--y",
                "0.0",
                "--profiles",
                "collision_only",
                "--output",
                str(out_check),
            ]
        )
        == 0
    )
    check_payload = json.loads(capsys.readouterr().out)
    assert check_payload["status"] == "PASS"
    assert out_check.is_file()

    out_run = tmp_path / "run.json"
    assert (
        main(
            [
                "run",
                str(field_asset_dir),
                "--scenario",
                "exchange_basic",
                "--slot-preset",
                "horizontal",
                "--unit-count",
                "2",
                "--exchange-x",
                "0.0",
                "--exchange-y",
                "0.0",
                "--duration",
                "0.1",
                "--telemetry",
                str(out_run),
            ]
        )
        == 0
    )
    run_payload = json.loads(capsys.readouterr().out)
    assert run_payload["status"] == "PASS"
    assert run_payload["prop_count"] == 2
    assert out_run.is_file()

    robot = _synthetic_robot_xml(tmp_path / "robot.xml")
    assert (
        main(
            [
                "view",
                str(field_asset_dir),
                "--scenario",
                "exchange_basic",
                "--robot",
                str(robot),
                "--profile",
                "collision_only",
                "--exchange-x",
                "0.0",
                "--exchange-y",
                "0.0",
                "--headless",
                "--steps",
                "20",
            ]
        )
        == 0
    )
    view_payload = json.loads(capsys.readouterr().out)
    assert view_payload["physics_status"] == "PASS"
    assert view_payload["steps"] == 20
