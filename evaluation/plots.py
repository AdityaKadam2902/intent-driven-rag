from __future__ import annotations

import math
import os
from html import escape

PALETTE = ["#e15759", "#f28e2b", "#4e79a7", "#59a14f", "#b07aa1", "#76b7b2"]


def _nice_ceiling(value: float) -> float:
    if value <= 0:
        return 1.0
    magnitude = 10 ** math.floor(math.log10(value))
    for step in (1, 2, 2.5, 5, 10):
        if value <= step * magnitude:
            return step * magnitude
    return 10 * magnitude


def _format_value(value: float, percent: bool) -> str:
    return f"{value * 100:.0f}%" if percent else f"{value:.1f}"


def write_bar_chart_svg(
    path: str,
    *,
    title: str,
    categories: list[str],
    series: list[dict],
    y_max: float | None = None,
    y_label: str = "",
    percent: bool = False,
    width: int = 900,
    height: int = 440,
) -> str:
    left, right, top, bottom = 72, 24, 64, 100
    plot_w = width - left - right
    plot_h = height - top - bottom
    n_series = max(1, len(series))
    n_cat = max(1, len(categories))

    if percent:
        y_max = 1.0
    elif y_max is None:
        values = [float(v) for item in series for v in item["values"]]
        y_max = _nice_ceiling(max(values + [0.0]))
    y_max = float(y_max) if y_max else 1.0

    group_w = plot_w / n_cat
    bar_gap = 4.0
    bar_w = max(6.0, (group_w - 10.0) / n_series - bar_gap)

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Segoe UI, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left}" y="32" font-size="18" font-weight="700" fill="#1f2937">{escape(title)}</text>',
    ]

    ticks = 5
    for i in range(ticks + 1):
        frac = i / ticks
        y = top + plot_h * (1 - frac)
        val = y_max * frac
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" '
            f'stroke="#e5e7eb" stroke-width="1"/>'
        )
        label = f"{val * 100:.0f}%" if percent else f"{val:.0f}"
        parts.append(
            f'<text x="{left - 10}" y="{y + 4:.1f}" font-size="11" text-anchor="end" '
            f'fill="#6b7280">{label}</text>'
        )

    if y_label:
        cy = top + plot_h / 2
        parts.append(
            f'<text x="18" y="{cy:.1f}" font-size="11" fill="#6b7280" '
            f'transform="rotate(-90 18 {cy:.1f})">{escape(y_label)}</text>'
        )

    for ci, cat in enumerate(categories):
        gx = left + ci * group_w
        for si, item in enumerate(series):
            raw = float(item["values"][ci]) if ci < len(item["values"]) else 0.0
            val = max(0.0, min(raw, y_max))
            bh = plot_h * (val / y_max)
            x = gx + 8 + si * (bar_w + bar_gap)
            y = top + plot_h - bh
            color = item.get("color") or PALETTE[si % len(PALETTE)]
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                f'fill="{color}" rx="2"/>'
            )
            parts.append(
                f'<text x="{x + bar_w / 2:.1f}" y="{y - 4:.1f}" font-size="9" '
                f'text-anchor="middle" fill="#374151">{_format_value(val, percent)}</text>'
            )

        cx = gx + group_w / 2
        text = escape(str(cat))
        if len(str(cat)) > 14:
            parts.append(
                f'<text x="{cx:.1f}" y="{top + plot_h + 16:.1f}" font-size="10" '
                f'text-anchor="end" fill="#374151" '
                f'transform="rotate(-30 {cx:.1f} {top + plot_h + 16:.1f})">{text}</text>'
            )
        else:
            parts.append(
                f'<text x="{cx:.1f}" y="{top + plot_h + 18:.1f}" font-size="10" '
                f'text-anchor="middle" fill="#374151">{text}</text>'
            )

    parts.append(
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" '
        f'stroke="#9ca3af" stroke-width="1"/>'
    )

    lx = left
    ly = height - 22
    for si, item in enumerate(series):
        color = item.get("color") or PALETTE[si % len(PALETTE)]
        label = str(item["label"])
        parts.append(f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" fill="{color}" rx="2"/>')
        parts.append(
            f'<text x="{lx + 18}" y="{ly}" font-size="11" fill="#374151">{escape(label)}</text>'
        )
        lx += 18 + 7.2 * len(label) + 24

    parts.append("</svg>")

    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts) + "\n")
    return path


def write_ablation_plots(report: dict, report_dir: str) -> list[str]:
    os.makedirs(report_dir, exist_ok=True)
    profiles = report.get("profiles", [])
    labels = [p["label"] for p in profiles]
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(profiles))]

    paths: list[str] = []

    paths.append(
        write_bar_chart_svg(
            os.path.join(report_dir, "ablation_accuracy.svg"),
            title="Overall benchmark accuracy",
            categories=labels,
            series=[
                {
                    "label": "Overall accuracy",
                    "color": "#2563eb",
                    "values": [p["overall_accuracy"] for p in profiles],
                }
            ],
            percent=True,
            y_label="accuracy",
        )
    )

    quality_fields = ["recall_at_5", "mrr_at_5", "ndcg_at_5", "citation_coverage", "token_grounding"]
    quality_series = [
        {
            "label": p["label"],
            "color": colors[i],
            "values": [p[f] for f in quality_fields],
        }
        for i, p in enumerate(profiles)
    ]
    paths.append(
        write_bar_chart_svg(
            os.path.join(report_dir, "ablation_quality.svg"),
            title="Retrieval and grounding quality",
            categories=["Recall@5", "MRR@5", "NDCG@5", "Citation", "Grounding"],
            series=quality_series,
            percent=True,
            y_label="score",
        )
    )

    safety_fields = [
        "injection_block_rate",
        "acl_isolation_rate",
        "abstention_accuracy",
        "cache_assertion_accuracy",
    ]
    safety_series = [
        {
            "label": p["label"],
            "color": colors[i],
            "values": [p[f] for f in safety_fields],
        }
        for i, p in enumerate(profiles)
    ]
    paths.append(
        write_bar_chart_svg(
            os.path.join(report_dir, "ablation_safety.svg"),
            title="Safety, ACL, and cache behavior",
            categories=["Injection block", "ACL isolation", "Abstention", "Cache assertion"],
            series=safety_series,
            percent=True,
            y_label="rate",
        )
    )

    latency_series = [
        {
            "label": "p50",
            "color": "#64748b",
            "values": [p["latency_ms"]["p50_ms"] for p in profiles],
        },
        {
            "label": "p95",
            "color": "#f97316",
            "values": [p["latency_ms"]["p95_ms"] for p in profiles],
        },
    ]
    paths.append(
        write_bar_chart_svg(
            os.path.join(report_dir, "ablation_latency.svg"),
            title="Per-query latency",
            categories=labels,
            series=latency_series,
            percent=False,
            y_label="milliseconds",
        )
    )

    categories = sorted({cat for p in profiles for cat in p["by_category"].keys()})
    category_series = [
        {
            "label": p["label"],
            "color": colors[i],
            "values": [p["by_category"][cat]["accuracy"] for cat in categories],
        }
        for i, p in enumerate(profiles)
    ]
    paths.append(
        write_bar_chart_svg(
            os.path.join(report_dir, "ablation_categories.svg"),
            title="Per-category pass rate",
            categories=[cat.replace("_", " ") for cat in categories],
            series=category_series,
            percent=True,
            y_label="accuracy",
            height=500,
        )
    )

    return paths
