"""Failure bucket constants and metrics."""

from __future__ import annotations

ROADWORK_BUCKETS = (
    "workers_visible",
    "heavy_machinery_visible",
    "lane_closure",
    "cones_barrels_active_context",
    "arrow_board",
    "road_repair_surface",
    "edge_of_frame_work_zone",
    "night_or_weather_work_zone",
    "signage_only_false_positive",
    "stored_cones_false_positive",
    "parked_vehicle_false_positive",
    "ambiguous_partial_setup",
)


def empty_bucket_counts() -> dict[str, int]:
    return {bucket: 0 for bucket in ROADWORK_BUCKETS}

