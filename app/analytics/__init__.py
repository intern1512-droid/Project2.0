"""Stage 3 post-processing analytics, heatmap generation, and PDF reporting."""

from app.analytics.processor import (
    AnalyticsError,
    compute_analytics_summary,
    compute_line_crossings,
    extract_frame_snapshot,
    generate_heatmap,
    load_tracking_json,
)

__all__ = [
    "AnalyticsError",
    "compute_analytics_summary",
    "compute_line_crossings",
    "extract_frame_snapshot",
    "generate_heatmap",
    "load_tracking_json",
]
