# rmuc-mujoco

An open-source RMUC field builder and simulation interface for MuJoCo.
Build a season's field from its pinned official CAD source, attach your robot and
controller, and use the same field for interactive evaluation and training
scenarios. The runtime depends on MuJoCo and NumPy, with no RL framework required.

The repository distributes code. Official sources and generated field assets
are downloaded and built locally; see [Asset policy](ASSET_POLICY.md).

## Quick start

Run these commands from the cloned repository. Python 3.10–3.13 are tested.
The official STEP download is about 1.25 GB; allow at least 5 GiB of free disk
space for conversion. Loading a finished pack does not require the CAD tools.

```bash
git clone https://github.com/ling37luo/rmuc-mujoco.git
cd rmuc-mujoco
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[build,viewer]'

rmuc-field setup ./local-rmuc2026-field \
  --heightfield-resolution 0.01 --include-surface-guide
rmuc-field verify ./local-rmuc2026-field
rmuc-field view ./local-rmuc2026-field
```

`setup` downloads verified sources into a local cache and creates a new pack.
It builds the default season, RMUC 2026; choose another registered season with
`--season`, and list the pinned sources with `rmuc-field source --season ID`.
The pack records its season, and later commands read it from the pack.
To inspect the pinned source identity first, run `rmuc-field source`.
Existing output directories are not overwritten; reuse a completed pack or
choose a new output directory. For source contact checks, add
`--keep-source-build ./runs/field-source` to the build command to retain the CAD
intermediates. If `venv` is unavailable, install your system's
Python venv component or use `uv venv .venv`, activate it, and run `uv pip install '.[build,viewer]'`.

A physical perimeter is an optional addition. For a newly built schema-2 pack:

```bash
rmuc-field fence-pack ./local-rmuc2026-field ./runs/field-fenced
rmuc-field view ./runs/field-fenced
```

This creates a new pack with a four-sided containment proxy. Its placement and
openings are approximations; the base `setup` output does not include this fence.

## Choose a profile

| Profile | Use | Contents |
| --- | --- | --- |
| `pro` | Maximum visual fidelity | The whole official CAD tessellation, available only in a `pro-pack` export |
| `full` | Interactive viewing and final evaluation | Simplified CAD visuals and field collision |
| `interactive_lite` | Optional visual experiment | Further reduced CAD meshes, available only in a `lite-pack` export |
| `collision_only` | Headless simulation and batch evaluation | Same physics, without CAD visual meshes |

`full` is the viewer default; batch runs default to `collision_only`.
`setup` and `build` simplify the CAD visuals to the release's full budget
(RMUC 2026: 450,000 faces; RMUC 2027: 800,000). For `pro`, build the same STEP
again at the same heightfield resolution with a budget above the drawing's face
count, keep that source build, and add it to a pack:

```bash
rmuc-field build --step ~/.cache/rmuc2026-mujoco/RMUC2026_V2.0.0.stp \
  --output ./runs/field-pro-build --heightfield-resolution 0.01 \
  --target-visual-faces 2300000 --keep-source-build ./runs/field-source-pro
rmuc-field pro-pack ./runs/field-source-pro ./local-rmuc2026-field ./runs/field-pro
```

`pro` shares collision with the other profiles. It splits large CAD groups
into pieces of at most 150,000 faces, which MuJoCo draws far faster than one
large mesh, and needs about 1–1.5 GB more memory than `full`.
Profiles in the same pack share collision and material parameters. The lite
profile has not demonstrated a consistent resource benefit, so it is not the
recommended performance option. See `rmuc-field lite-pack --help` to build one.
Use [`benchmark` and `benchmark-view`](docs/TRAINING.md#performance-and-parallel-layout)
to compare worker layouts, memory and visible frame throughput on your host.

## Display and interaction

```bash
rmuc-field view ./local-rmuc2026-field \
  --profile full --lighting flat --livery off
```

- **L** toggles cast shadows; **G** toggles the optional rulebook livery.
- These shortcuts require the `viewer` extra and a focused Linux/X11 viewer.
  Other platforms can use the startup flags above.
- Livery is visual only. The source illustration contains baked objects and
  shadows, so it is a guide rather than a clean material texture. Each season
  takes its rulebook's overhead render; the RMUC 2027 figure is coarser, about
  3 cm per pixel.
- The RMUC 2027 drawing paints the floor near black; packs display it in the
  RMUC 2026 floor colour. The drawing's colours stay in the pack manifest.

To drive the included example rover on an available ordinary-slope route:

```bash
rmuc-field view ./local-rmuc2026-field \
  --scenario slope_basic --profile full --control human --camera spawn
```

**W/S** set forward/reverse motion, **A/D** steer, **E** straightens, **X** stops,
**1–4** select speed, and **R** resets. These example commands stay active until
changed. Autonomous slope and fly-ramp examples are in the [training guide](docs/TRAINING.md).

## Attach your robot

Supply a robot-only MJCF and a controller for its actuators. This public example
checks composition and stepping with a passive sphere; it does not drive a robot:

```bash
rmuc-field view ./local-rmuc2026-field \
  --robot examples/simple_robot.xml \
  --controller examples/controller_template.py:make \
  --profile collision_only --headless --steps 1000
```

After creating your own `robot.xml` and `controller.py`, use:

```bash
rmuc-field view ./local-rmuc2026-field \
  --robot ./robot.xml --controller ./controller.py:make \
  --control policy --profile full
```

The [controller template](examples/controller_template.py) shows a factory
returning a callback that reads state and writes `data.ctrl`. The template
writes zero actions; replace it with your control logic. Optional `press_name`
and `release_name` methods receive keyboard events. Declare `viewer_keys` to
reserve those keys from MuJoCo's native shortcuts. A viewer without a
controller is passive.

Python integrations use the same composition:

```python
from rmuc_mujoco import FieldAsset, compose_with_robot

field = FieldAsset.open("./local-rmuc2026-field", verify=True)
model, data = compose_with_robot(field, "./robot.xml", profile="collision_only")
```

Use the package loaders to inject the verified floating-point heightfield.
Loading the XML directly uses its quantized bootstrap image. Composition
inherits global solver options from the parent robot; check the resulting
`model.opt.timestep` and solver settings. Field entrypoints use a 2 ms timestep.

## Scenarios and current scope

| Scenario | Available support |
| --- | --- |
| `full_eval` | Complete field viewing and external robot evaluation |
| `turn_basic` | Screened flat starts; spin, arc and reversal batches |
| `slope_basic` | Screened routes; separate uphill, downhill and roundtrip results |
| `fly_ramp_north`, `fly_ramp_south` | RMUC 2026 only: jump episodes and same-source local training regions |
| `stairs_basic` | Source-checked isolated steps; paired wheel checks and robot traversal |
| `high_point_basic` | RMUC 2027 only: measured high-point levels and risers, published as climb routes |
| `tunnel_basic` | Tunnel packs: a through and an over route per roof, told apart where the body crosses the roof |
| `boundary_contact` | Source-screened perimeter contact and whole-rover corner approach/retreat checks |
| `exchange_basic` | RMUC 2026 default (extensible): parametric 3D exchange cavity, multi-unit spawning and insertion/hold evaluation |

The [training guide](docs/TRAINING.md) covers commands, controller interfaces
and parallel execution. The [Isaac adapter](adapters/isaac/README.md) exports
field data and provides a separate PhysX contact probe.

`rmuc-field check PACK --source-manifest SOURCE/manifest.json --output runs/check.json`
runs the [portable field regression](docs/TRAINING.md#one-command-field-regression)
with included robots and automatically generated routes. The report separates
field checks from robot task outcomes and identifies unavailable pack features.

The main collision surface is a single-height-per-XY heightfield. Underpasses,
stacked surfaces and overhangs are not represented correctly, except for tunnels:
the optional `tunnel-pack` lowers the heightfield under each tunnel roof and adds
the roof as source-derived collision, so robots can drive through (250 mm
clearance) or over. The 2027 high points (制高点) stay inside that scope: a
stepped platform has one surface per XY, so the heightfield carries it and no
part of the build is replaced. Without `--robot`, those routes drive a
big-wheel step rover that climbs the 200 mm risers; the four-wheel rover used
elsewhere cannot.
An optional source-wall export adds local convex
collision. Selected wall, perimeter, reachable corner, tunnel and high-point
checks are in the regression; these do not cover every structure or robot.
Dynamic match mechanisms are outside the current locomotion baseline.

Packs therefore retain `DRAFT_BLOCKED`: file verification and individual route
checks do not establish whole-field physical accuracy. This label does not
prevent using the existing scenario tools; evaluate the contacts and routes
needed by your robot. `dry`, `low` and `high` are optional friction sensitivity
presets, not measured official material values; omit `--friction` to retain the
pack's parameters. The project is an unofficial simulator.

## Documentation and development

- [Training and evaluation](docs/TRAINING.md)
- [Roadmap: six scoped tasks](ROADMAP.md)
- [Changelog](CHANGELOG.md) and [contributing](CONTRIBUTING.md)
- [Technical references](DESIGN_REFERENCES.md)
- [Asset policy](ASSET_POLICY.md) and [third-party notices](THIRD_PARTY_NOTICES.md)

For more options, run `rmuc-field --help` or a subcommand's `--help`.
Tests use synthetic fixtures and do not download official assets.

## 中文说明

本仓库提供统一的 RMUC 场地、机器人接入和训练场景接口，按赛季（`--season`）
选择官方图纸，目前登记了 RMUC 2026 与 RMUC 2027。官方文件由使用者在本地下载并生成
场地包；仓库中不包含场地资产或特定机器人的策略。
交互查看使用 `full`，批量仿真使用 `collision_only`。普通坡和飞坡已有可运行示例；
台阶、墙面、围栏、隧道与可达角落已有局部接触检查，可通过 `check` 统一运行。
RMUC 2027 的制高点由 `high-point-check` 量测并生成可攀爬路线，供
`--scenario high_point_basic` 的 `run`/`view` 使用。
RMUC 2026 默认提供参数化三维兑矿槽与多能量单元的 `exchange-check` 与
`--scenario exchange_basic`（支持接入外部机器人与自定义道具网格，并预留 2027 赛季参数扩展）。
复杂台阶组合、多层结构和任意机器人的通行能力仍不属于已验证范围。
