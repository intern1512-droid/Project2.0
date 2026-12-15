"""PDF report generator using Matplotlib charts and ReportLab."""

from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _save_class_chart(class_counts: Dict[str, int], out_path: Path) -> None:
    """Render per-class unique object counts bar chart via Matplotlib."""
    non_zero = {k: v for k, v in class_counts.items() if v > 0}
    data = non_zero if non_zero else class_counts
    labels = list(data.keys())
    values = list(data.values())

    fig, ax = plt.subplots(figsize=(6.4, 2.8), dpi=150)
    bars = ax.bar(labels, values, color="#2563eb", edgecolor="#1e40af")
    ax.set_title("Unique Objects by Class", fontsize=11, fontweight="bold")
    ax.set_ylabel("Unique Count")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_ylim(0, max(1, max(values) + 1))
    plt.xticks(rotation=30, ha="right", fontsize=8)
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.08,
            f"{int(h)}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_direction_chart(direction_counts: Dict[str, int], out_path: Path) -> None:
    """Render movement direction distribution bar chart via Matplotlib."""
    labels = list(direction_counts.keys())
    values = list(direction_counts.values())

    fig, ax = plt.subplots(figsize=(6.4, 2.8), dpi=150)
    ax.bar(labels, values, color="#0284c7", edgecolor="#0369a1")
    ax.set_title("Dominant Movement Direction Distribution", fontsize=11, fontweight="bold")
    ax.set_ylabel("Object Count")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_ylim(0, max(1, max(values) + 1))
    plt.xticks(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_timeline_chart(objects_over_time: Dict[str, List[Any]], out_path: Path) -> None:
    """Render active objects over video time line chart via Matplotlib."""
    ts = objects_over_time.get("timestamps_sec") or [0.0]
    counts = objects_over_time.get("counts") or [0]

    fig, ax = plt.subplots(figsize=(6.4, 2.6), dpi=150)
    ax.plot(ts, counts, color="#16a34a", linewidth=1.8)
    ax.fill_between(ts, counts, color="#16a34a", alpha=0.18)
    ax.set_title("Active Tracked Objects Over Time", fontsize=11, fontweight="bold")
    ax.set_xlabel("Video Time (seconds)")
    ax.set_ylabel("Objects in Frame")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.set_ylim(0, max(1, max(counts) + 1))
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _styled_table(data: List[List[Any]], col_widths: Optional[List[float]] = None) -> Table:
    """Create a consistently styled ReportLab table."""
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("ALIGN", (1, 1), (-1, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def _save_prediction_chart(
    prediction: Dict[str, Any], video_info: Dict[str, Any], out_path: Path
) -> None:
    """Render a clean past + predicted trajectory diagram in pixel coordinates."""
    width = max(100, int(video_info.get("width") or 640))
    height = max(100, int(video_info.get("height") or 360))
    past = prediction.get("past_points") or []
    pred = prediction.get("predicted_points") or []

    fig, ax = plt.subplots(figsize=(6.2, 3.2), dpi=150)
    if past:
        px = [p["x"] for p in past]
        py = [p["y"] for p in past]
        ax.plot(px, py, color="#2563eb", linewidth=2.2, label="Observed Path")
        ax.scatter([px[-1]], [py[-1]], color="#16a34a", s=35, zorder=5, label="Anchor Point")
    if pred:
        fx = ([past[-1]["x"]] if past else []) + [p["x"] for p in pred]
        fy = ([past[-1]["y"]] if past else []) + [p["y"] for p in pred]
        ax.plot(fx, fy, color="#f59e0b", linestyle="--", linewidth=2.0, label="Predicted (estimate)")
        for p in pred[::2]:
            circle = plt.Circle(
                (p["x"], p["y"]),
                p["uncertainty_radius_px"],
                color="#f59e0b",
                alpha=0.14,
            )
            ax.add_patch(circle)

    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)  # Image coordinates (y grows downward)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(
        f"Track #{prediction.get('track_id')} ({prediction.get('class_name')}) — Predicted (estimate)",
        fontsize=10,
        fontweight="bold",
    )
    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(fontsize=7.5, loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def generate_pdf_report(
    output_pdf_path: Path | str,
    analytics: Dict[str, Any],
    heatmap_path: Path | str,
    line_crossings: Optional[Dict[str, Any]] = None,
    zone_stats: Optional[Dict[str, Any]] = None,
    zone_map_path: Optional[Path | str] = None,
    prediction_example: Optional[Dict[str, Any]] = None,
) -> Path:
    """Build a multi-section PDF analytics report on disk."""
    out_path = Path(output_pdf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    video_info = analytics.get("video_info", {})
    stats = analytics.get("statistics", {})
    objects = analytics.get("objects", [])
    timeline = analytics.get("objects_over_time", {})

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=18,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=6,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=12.5,
        textColor=colors.HexColor("#1e3a8a"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = styles["BodyText"]
    body_style.fontSize = 9.5

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    story: List[Any] = []

    story.append(Paragraph("Multi-Object Detection &amp; Movement Tracking Report", title_style))
    story.append(
        Paragraph(
            f"Generated: <b>{generated_at}</b> &nbsp;|&nbsp; Source File: <b>{video_info.get('filename', 'N/A')}</b>",
            body_style,
        )
    )
    story.append(Spacer(1, 10))

    # 1. Video Metadata
    story.append(Paragraph("1. Video Information", heading_style))
    info_rows = [
        ["Property", "Value", "Property", "Value"],
        [
            "Filename",
            str(video_info.get("filename", "-")),
            "Resolution",
            f"{video_info.get('width', '-')} x {video_info.get('height', '-')}",
        ],
        [
            "Duration",
            f"{video_info.get('duration_seconds', '-')} s",
            "Source FPS",
            f"{video_info.get('fps', '-')}",
        ],
        [
            "Frames Processed",
            f"{video_info.get('processed_frames', '-')} / {video_info.get('frame_count', '-')}",
            "Frame Skip",
            f"{video_info.get('frame_skip', 1)}",
        ],
        [
            "Processing Time",
            f"{video_info.get('processing_time_seconds', '-')} s",
            "Processing Speed",
            f"{video_info.get('processing_fps', '-')} fps",
        ],
    ]
    story.append(_styled_table(info_rows, col_widths=[1.4 * inch, 2.0 * inch, 1.4 * inch, 2.0 * inch]))

    # 2. Summary Statistics
    story.append(Paragraph("2. Object Detection &amp; Category Statistics", heading_style))
    summary_rows = [
        ["Metric", "Count", "Metric", "Count"],
        ["Total Unique Objects", stats.get("total_unique_objects", 0), "Humans (Person)", stats.get("humans", 0)],
        ["Vehicles (Total)", stats.get("vehicles", 0), "Animals (Total)", stats.get("animals", 0)],
        ["Cars", stats.get("cars", 0), "Motorcycles", stats.get("motorcycles", 0)],
        ["Buses", stats.get("buses", 0), "Trucks", stats.get("trucks", 0)],
        ["Bicycles", stats.get("bicycles", 0), "Peak in Frame", stats.get("peak_simultaneous_objects", 0)],
    ]
    story.append(_styled_table(summary_rows, col_widths=[1.8 * inch, 1.6 * inch, 1.8 * inch, 1.6 * inch]))
    story.append(Spacer(1, 6))

    id_list = stats.get("track_ids") or []
    id_preview = ", ".join(f"#{i}" for i in id_list[:40])
    if len(id_list) > 40:
        id_preview += f" ... (+{len(id_list) - 40} more)"
    story.append(
        Paragraph(
            f"<b>Tracked IDs ({len(id_list)}):</b> {id_preview or 'None'}",
            body_style,
        )
    )

    # 3. Movement Analysis (strictly in pixels)
    story.append(Paragraph("3. Movement Analysis (Measured in Pixels)", heading_style))
    story.append(
        Paragraph(
            f"Average Net Displacement: <b>{stats.get('avg_displacement_px', 0)} pixels</b> &nbsp;|&nbsp; "
            f"Max Net Displacement: <b>{stats.get('max_displacement_px', 0)} pixels</b> &nbsp;|&nbsp; "
            f"Average Path Length: <b>{stats.get('avg_path_length_px', 0)} pixels</b>",
            body_style,
        )
    )
    story.append(Spacer(1, 6))

    if objects:
        obj_rows = [["Track ID", "Class", "Frames", "Net Disp. (pixels)", "Path Len. (pixels)", "Direction"]]
        for obj in objects[:60]:
            obj_rows.append(
                [
                    f"#{obj['track_id']}",
                    obj["class_name"],
                    f"{obj['first_frame']}–{obj['last_frame']}",
                    f"{obj['displacement_px']} pixels",
                    f"{obj['path_length_px']} pixels",
                    obj["dominant_direction"],
                ]
            )
        story.append(
            _styled_table(
                obj_rows,
                col_widths=[0.8 * inch, 1.0 * inch, 1.1 * inch, 1.35 * inch, 1.35 * inch, 1.2 * inch],
            )
        )
        if len(objects) > 60:
            story.append(
                Paragraph(
                    f"Showing first 60 of {len(objects)} tracked objects.",
                    body_style,
                )
            )
    else:
        story.append(Paragraph("No target objects were detected in this video.", body_style))

    # 4. Entry / Exit Line Crossing Stats
    story.append(Paragraph("4. Entry / Exit Line Crossing Statistics", heading_style))
    if line_crossings and line_crossings.get("line"):
        ln = line_crossings["line"]
        story.append(
            Paragraph(
                f"Counting Line: ({ln['x1']}, {ln['y1']}) &rarr; ({ln['x2']}, {ln['y2']}) &nbsp;|&nbsp; "
                f"<b>IN: {line_crossings.get('total_in', 0)}</b> &nbsp;|&nbsp; "
                f"<b>OUT: {line_crossings.get('total_out', 0)}</b> &nbsp;|&nbsp; "
                f"<b>Net: {line_crossings.get('net', 0)}</b>",
                body_style,
            )
        )
        story.append(Spacer(1, 6))
        by_cls = line_crossings.get("by_class") or {}
        if by_cls:
            io_rows = [["Class", "IN", "OUT", "Net"]]
            for cname, counts in by_cls.items():
                cin = int(counts.get("in", 0))
                cout = int(counts.get("out", 0))
                io_rows.append([cname, cin, cout, cin - cout])
            story.append(_styled_table(io_rows, col_widths=[2.0 * inch, 1.6 * inch, 1.6 * inch, 1.6 * inch]))
        else:
            story.append(Paragraph("No objects crossed the configured line.", body_style))
    else:
        story.append(
            Paragraph(
                "No entry/exit counting line was configured on the dashboard prior to report export.",
                body_style,
            )
        )

    # 5. Analytics Charts & Heatmap
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        cls_chart = tmp / "class_chart.png"
        dir_chart = tmp / "dir_chart.png"
        time_chart = tmp / "time_chart.png"

        _save_class_chart(stats.get("class_counts") or {}, cls_chart)
        _save_direction_chart(stats.get("direction_counts") or {}, dir_chart)
        _save_timeline_chart(timeline, time_chart)

        story.append(Paragraph("5. Visual Analytics Charts", heading_style))
        for chart_file in (cls_chart, dir_chart, time_chart):
            story.append(RLImage(str(chart_file), width=6.4 * inch, height=2.6 * inch))
            story.append(Spacer(1, 8))

        story.append(Paragraph("6. Movement Density Heatmap", heading_style))
        hm_path = Path(heatmap_path)
        if hm_path.exists() and hm_path.stat().st_size > 0:
            w = max(1, int(video_info.get("width", 640)))
            h = max(1, int(video_info.get("height", 360)))
            render_w = 6.2 * inch
            render_h = min(4.2 * inch, render_w * (h / float(w)))
            story.append(RLImage(str(hm_path), width=render_w, height=render_h))
        else:
            story.append(Paragraph("Heatmap image unavailable.", body_style))

        # 7. Interactive Zone Statistics & Zone Map
        story.append(Paragraph("7. Zone Analytics &amp; Dwell Times", heading_style))
        z_list = (zone_stats or {}).get("zones") or []
        if z_list:
            z_rows = [["Zone", "Type", "Entries", "Exits", "Unique", "Avg Dwell", "Max Dwell"]]
            for z in z_list:
                avg_dw = f"{z['avg_dwell_time_sec']} s" if z.get("avg_dwell_time_sec") is not None else "-"
                max_dw = f"{z['max_dwell_time_sec']} s" if z.get("max_dwell_time_sec") is not None else "-"
                z_rows.append(
                    [
                        z.get("name", "-"),
                        z.get("type", "-"),
                        z.get("entry_count", 0),
                        z.get("exit_count", 0),
                        z.get("unique_objects_visited", 0),
                        avg_dw,
                        max_dw,
                    ]
                )
            story.append(
                _styled_table(
                    z_rows,
                    col_widths=[1.4 * inch, 0.7 * inch, 0.8 * inch, 0.75 * inch, 0.8 * inch, 1.15 * inch, 1.15 * inch],
                )
            )
            story.append(Spacer(1, 8))
            if zone_map_path and Path(zone_map_path).exists():
                w = max(1, int(video_info.get("width", 640)))
                h = max(1, int(video_info.get("height", 360)))
                render_w = 6.2 * inch
                render_h = min(4.2 * inch, render_w * (h / float(w)))
                story.append(RLImage(str(zone_map_path), width=render_w, height=render_h))
        else:
            story.append(
                Paragraph(
                    "No custom zones were configured prior to report export.",
                    body_style,
                )
            )

        # 8. Trajectory Prediction Example (estimate)
        if prediction_example and prediction_example.get("has_prediction"):
            story.append(Paragraph("8. Object Trajectory Prediction (Estimate)", heading_style))
            acc = prediction_example.get("accuracy") or {}
            acc_text = (
                f"Estimated Avg Error: <b>{acc['avg_error_px']} pixels</b> "
                f"(Max: {acc['max_error_px']} pixels over {acc['num_points']} pts)"
                if acc.get("available")
                else "Accuracy check unavailable for this track length."
            )
            story.append(
                Paragraph(
                    f"Track <b>#{prediction_example['track_id']}</b> ({prediction_example['class_name']}) "
                    f"&bull; Method: <b>{prediction_example['method']}</b> "
                    f"&bull; Horizon: <b>{prediction_example['horizon_sec']} s</b> "
                    f"&bull; Est. Velocity: <b>{prediction_example['velocity_px_per_sec']} pixels/s</b><br/>"
                    f"{acc_text}. <i>Note: Short-term estimate; less accurate for sudden turns or stops.</i>",
                    body_style,
                )
            )
            story.append(Spacer(1, 6))
            pred_chart = tmp / "prediction_chart.png"
            _save_prediction_chart(prediction_example, video_info, pred_chart)
            story.append(RLImage(str(pred_chart), width=6.0 * inch, height=3.1 * inch))

        # 9. Vehicles & Number Plates (ANPR)
        vehicles = [
            o for o in objects
            if o.get("class_name") in {"car", "motorcycle", "bus", "truck"}
        ]
        story.append(Paragraph("9. Vehicles &amp; Number Plates (ANPR)", heading_style))
        if vehicles:
            plate_rows = [["Vehicle ID", "Type", "Plate Text", "Confidence", "First / Last Seen", "On Screen"]]
            for v in vehicles[:60]:
                p_txt = v.get("plate_text") or "Not detected"
                if v.get("plate_text") and v.get("plate_uncertain"):
                    p_txt = f"{p_txt} (Uncertain)"
                p_conf = (
                    f"{float(v['plate_confidence']) * 100:.1f}%"
                    if v.get("plate_confidence") is not None
                    else "-"
                )
                fs = v.get("first_seen_sec", "-")
                ls = v.get("last_seen_sec", "-")
                dur = v.get("time_on_screen_sec", "-")
                plate_rows.append(
                    [
                        f"#{v['track_id']}",
                        str(v.get("class_name", "-")),
                        p_txt,
                        p_conf,
                        f"{fs}s - {ls}s",
                        f"{dur}s",
                    ]
                )
            story.append(
                _styled_table(
                    plate_rows,
                    col_widths=[0.85 * inch, 0.9 * inch, 1.55 * inch, 0.9 * inch, 1.45 * inch, 0.95 * inch],
                )
            )
        else:
            story.append(Paragraph("No tracked motor vehicles (car, motorcycle, bus, truck) in this video.", body_style))

        doc = SimpleDocTemplate(
            str(out_path),
            pagesize=letter,
            leftMargin=0.75 * inch,
            rightMargin=0.75 * inch,
            topMargin=0.65 * inch,
            bottomMargin=0.65 * inch,
        )
        doc.build(story)

    return out_path
