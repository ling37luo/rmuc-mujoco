"""Official RMUC seasons this project can build fields from.

A season pins its official sources (the STEP drawing and the rulebooks used by
the builder) and lists the features that exist only on that season's field.
The season is chosen once when a field is built.  Every later command derives
it from the STEP identity recorded in the pack, so a pack cannot be read as a
different season.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Mapping

if TYPE_CHECKING:
    from ..scenarios import ScenarioSpec

# Season-only field features.  Core code offers a feature's scenarios and
# checks only when the pack's season lists it, and imports the season's code
# for it lazily, so other seasons never load it.
FLY_RAMPS = "fly_ramps"
TUNNELS = "tunnels"
HIGH_POINTS = "high_points"
EXCHANGE = "exchange"


@dataclass(frozen=True)
class OfficialFile:
    """An official download pinned by exact size and SHA-256."""

    url: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class ReviewedRulebook:
    """The newest rulebook checked for field changes, not a build input."""

    version: str
    publication_date: str
    file: OfficialFile
    review_date: str
    # (key, finding) pairs from comparing the field chapter with the build input.
    field_chapter_findings: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class TunnelRoof:
    """One tunnel roof, identified by its part in the build's source GLB.

    The covered span is the roof's lowest underside face: the heightfield is
    lowered to the channel floor there and the roof becomes a collision mesh.
    """

    tunnel_id: str
    source_part_index: int
    # CAD-frame search box (x0, x1, y0, y1) that contains exactly this roof.
    search_box_xy_m: tuple[float, float, float, float]
    # Expected covered-span size along CAD x and y, from the official drawing.
    covered_span_m: tuple[float, float]


@dataclass(frozen=True)
class HighPoint:
    """One 制高点: an 800 mm platform reached by climbing three 200 mm steps.

    Rulebook 4.2.4 places the high point in the base area and joins it to the
    trapezoid highland with three steps; figure 4-17 dimensions them as 200 mm
    risers with 300 mm treads.  The platform and its steps are drawn in the
    source and the collision heightfield already represents them, so the record
    pins where to measure and what the build must reproduce; it never changes
    field geometry.
    """

    high_point_id: str
    # CAD-frame box (x0, x1, y0, y1) around the platform and both step flights.
    search_box_xy_m: tuple[float, float, float, float]
    # Levels above the base-area floor around the high point, not above z = 0.
    platform_top_m: float
    step_rise_m: float
    step_tread_m: float
    # The level the trapezoid highland sits at, where the three-step flight lands.
    highland_level_m: float
    highland_step_count: int
    floor_step_count: int
    # Unit XY direction, from the platform centre, of each flight in the drawing.
    # Each flight descends along its own direction, so a climb runs the other way.
    highland_flight_xy: tuple[float, float]
    floor_flight_xy: tuple[float, float]


@dataclass(frozen=True)
class SourceWall:
    """An official wall that the optional source-wall layer gives convex contact.

    An exact wall is one closed convex part of the build GLB.  A derived wall is
    the convex hull of one part's vertices inside ``hull_box_xy_m`` (CAD frame,
    before translation), for a wall the drawing merges into a larger part; the
    hull is checked face by face against that part's own triangles.
    """

    source_part_index: int
    # The y end that stands free; the other end is built into the perimeter.
    free_end: str
    # 1 cm heightfield nodes under the wall roof, all handed to the wall mesh.
    roof_nodes: int
    hull_vertices: int
    hull_triangles: int
    hull_volume_m3: float
    hull_box_xy_m: tuple[float, float, float, float] | None = None
    # Derived walls only: roof nodes at the wall ends that the builder's spike
    # filter left low, and side area of the hull that no part triangle covers.
    spike_filtered_end_nodes: int = 0
    uncovered_side_area_m2: float = 0.0


@dataclass(frozen=True)
class FieldSource:
    """One official STEP release of a season's field drawing."""

    season_id: str
    version: str
    step: OfficialFile
    step_product: str
    source_page: str
    # Visual mesh groups a correct conversion of this STEP produces; the pack
    # exporter rejects a source build with any other count.
    visual_mesh_count: int
    # The unsimplified GLB that the builder writes for this STEP; source-bound
    # checks address its parts by index.
    source_glb_sha256: str
    tunnel_roofs: tuple[TunnelRoof, ...] = ()
    high_points: tuple[HighPoint, ...] = ()
    # Parts of that GLB reviewed for isolated stair risers.  A release without
    # them has no stair evidence yet; the stair check refuses it.
    stair_parts: tuple[int, ...] = ()
    # Outer XY extents of the CAD assembly the perimeter fence is placed in.  A
    # build with another outline, or a release without one, gets no fence.
    cad_outer_extents_xy_m: tuple[float, float] | None = None
    # Walls of the optional source-wall layer and the layer kind a pack records
    # for them.  A release without walls offers no source-wall layer.
    source_walls: tuple[SourceWall, ...] = ()
    wall_layer_kind: str | None = None
    # Visual face budget of a default build, whose CAD meshes the full
    # profile shows.  A budget above the drawing's face count keeps the whole
    # tessellation; a pro source build uses one.
    full_visual_faces: int = 2_300_000
    # (material id, source RGBA displayed in its place).  The drawing's own
    # colour stays in each visual mesh's rgba.
    display_stand_in_rgba: tuple[tuple[str, tuple[float, float, float, float]], ...] = ()


@dataclass(frozen=True)
class SurfaceGuideSource:
    """The rulebook page rendered as the optional overhead surface guide."""

    version: str
    publication_date: str
    file: OfficialFile
    overhead_pdf_page: int
    # Source-image pixels (left, top, right, bottom) on the drawing's outer
    # rectangle.  None crops the white page margin, which suits a render whose
    # frame is that rectangle.
    crop_ltrb_px: tuple[int, int, int, int] | None = None
    # The rulebook figures put the red side on the left.  True where the
    # drawing's red side is +x: the guide is the figure turned half a turn.
    rotate_180: bool = False


@dataclass(frozen=True)
class ExchangePropSpec:
    """Movable exchange prop envelope and mass bounds for one season."""

    kind: str
    rulebook_version: str
    rulebook_sha256: str
    rulebook_pdf_page: int
    rulebook_figure: str
    overall_height_m: float
    solid_end_diameter_m: float
    open_end_diameter_m: float
    nominal_mass_kg: float
    mass_range_kg: tuple[float, float]
    default_friction: tuple[float, float, float] = (1.0, 0.005, 0.0001)


@dataclass(frozen=True)
class ExchangeSlotSpec:
    """Parametric 3D exchange-cavity geometry for simulation and evaluation.

    The cavity is built from convex staves, lead-in chamfer plates and a solid
    backstop so props can physically enter the opening rather than colliding
    with a single-valued 2.5D heightfield envelope.
    """

    slot_kind: str
    cavity_inner_diameter_m: float
    cavity_depth_m: float
    wall_thickness_m: float = 0.020
    back_thickness_m: float = 0.020
    lead_in_chamfer_depth_m: float = 0.025
    lead_in_mouth_diameter_m: float = 0.150
    ring_segments: int = 16
    default_friction: tuple[float, float, float] = (0.6, 0.005, 0.0001)
    claim_boundary: str = (
        "parametric 3D cavity proxy with convex staves and lead-in chamfer; "
        "dimensions and friction are not official CAD or measured material values"
    )


@dataclass(frozen=True)
class ExchangeSeasonSpec:
    """Season-bound default prop, cavity and insertion criteria for exchange."""

    prop: ExchangePropSpec
    slot: ExchangeSlotSpec
    default_slot_height_above_ground_m: float = 0.45
    default_min_center_depth_m: float = 0.045
    default_max_radial_offset_m: float = 0.020
    default_max_axis_tilt_deg: float = 15.0
    default_hold_duration_s: float = 0.50


@dataclass(frozen=True)
class Season:
    id: str
    title: str
    # Oldest first; the last source is what ``setup`` downloads by default.
    sources: tuple[FieldSource, ...]
    rule_centre: str
    last_reviewed_rulebook: ReviewedRulebook
    surface_guide: SurfaceGuideSource | None
    core_battlefield_size_m: tuple[float, float]
    features: frozenset[str]
    # Returns the season's scenario table; None means the core table only.
    scenario_table: Callable[[], Mapping[str, ScenarioSpec]] | None = None
    # Season-pinned exchange prop/cavity defaults; None until a season's
    # exchange dimensions are recorded.
    exchange_spec: ExchangeSeasonSpec | None = None

    @property
    def default_source(self) -> FieldSource:
        return self.sources[-1]

    def has(self, feature: str) -> bool:
        return feature in self.features

    def require(self, feature: str) -> None:
        if feature not in self.features:
            raise ValueError(f"{self.title} fields have no {feature.replace('_', ' ')}")


from .rmuc2026 import SEASON as RMUC2026  # noqa: E402
from .rmuc2027 import SEASON as RMUC2027  # noqa: E402

SEASONS: dict[str, Season] = {season.id: season for season in (RMUC2026, RMUC2027)}
DEFAULT_SEASON_ID = RMUC2026.id


def season_ids() -> tuple[str, ...]:
    return tuple(SEASONS)


def get_season(season_id: str) -> Season:
    try:
        return SEASONS[season_id]
    except KeyError:
        known = ", ".join(SEASONS)
        raise ValueError(f"unknown season {season_id!r}; known seasons: {known}") from None


def source_for_step(sha256: object, size_bytes: object = None) -> FieldSource | None:
    """Return the registered source with this STEP identity, if any."""

    for season in SEASONS.values():
        for source in season.sources:
            if source.step.sha256 == sha256 and (
                size_bytes is None or source.step.size_bytes == size_bytes
            ):
                return source
    return None


def season_of(source: FieldSource) -> Season:
    return SEASONS[source.season_id]


__all__ = [
    "DEFAULT_SEASON_ID",
    "EXCHANGE",
    "ExchangePropSpec",
    "ExchangeSeasonSpec",
    "ExchangeSlotSpec",
    "FLY_RAMPS",
    "HIGH_POINTS",
    "FieldSource",
    "HighPoint",
    "OfficialFile",
    "RMUC2026",
    "RMUC2027",
    "ReviewedRulebook",
    "SEASONS",
    "Season",
    "SourceWall",
    "SurfaceGuideSource",
    "TUNNELS",
    "TunnelRoof",
    "get_season",
    "season_ids",
    "season_of",
    "source_for_step",
]
