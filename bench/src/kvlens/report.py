from __future__ import annotations

import html
from datetime import datetime, timezone
from typing import Any, Dict, List

from . import __version__


def build_report(
    endpoint: str,
    model: str,
    levels: List[Dict[str, Any]],
    config: Dict[str, Any],
    hardware_note: str = "",
    metadata_extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    metadata = {
        "kvlensVersion": __version__,
        "methodology": (
            "Warmup excluded; TTFT measured to first content/reasoning chunk (SSE comment keep-alives ignored); "
            "TPOT computed from decode span over completion_tokens-1; server usage.completion_tokens preferred "
            "over chunk counting when present; client thread-pool queueing excluded from per-request TTFT."
        ),
    }
    if metadata_extra:
        metadata.update(metadata_extra)

    return {
        "schema": "kvlens.benchmark/v1",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "model": model,
        "hardwareNote": hardware_note,
        "config": config,
        "levels": levels,
        "metadata": metadata,
    }


def render_markdown_report(report: Dict[str, Any]) -> str:
    lines = [
        "# KVLens benchmark report",
        "",
        f"- Endpoint: `{report['endpoint']}`",
        f"- Model: `{report['model']}`",
        f"- Time (UTC): `{report['createdAt']}`",
    ]
    if report.get("hardwareNote"):
        lines.append(f"- Hardware: {report['hardwareNote']}")
    cfg = report["config"]
    lines += [
        f"- Workload: input≈{cfg['inputTokens']} tokens, output={cfg['outputTokens']} tokens, "
        f"shared prefix={cfg.get('sharedPrefixTokens', 0)} tokens, temperature={cfg['temperature']}",
        "",
        "| Concurrency | RPS | Output tok/s | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | TPOT p95 (ms) | Errors |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lv in report["levels"]:
        lines.append(
            f"| {lv['concurrency']} | {lv['rps']:.2f} | {lv['outputTokensPerSec']:.1f} | "
            f"{lv['ttftMs']['p50']:.1f} | {lv['ttftMs']['p95']:.1f} | "
            f"{lv['tpotMs']['p50']:.2f} | {lv['tpotMs']['p95']:.2f} | "
            f"{lv['errors']}/{lv['requests']} |"
        )
    lines += [
        "",
        "## Methodology",
        "",
        report["metadata"]["methodology"],
        "",
        "Import the `.json` file into KVLens (`实测校准` / `Calibrate`) to calibrate planner estimates.",
        "",
    ]
    return "\n".join(lines)


def _line_chart_svg(
    title: str,
    x_values: List[int],
    series: List[tuple[str, List[float], str]],
    unit: str,
) -> str:
    width, height = 560, 260
    left, right, top, bottom = 54, 20, 38, 40
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_y = max([v for _, vals, _ in series for v in vals] + [1.0]) * 1.12

    def x_pos(i: int) -> float:
        if len(x_values) <= 1:
            return left + plot_w / 2
        return left + plot_w * i / (len(x_values) - 1)

    def y_pos(v: float) -> float:
        return top + plot_h * (1 - v / max_y)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}" style="width:100%;height:auto">',
        f'<text x="{left}" y="20" font-size="13" font-weight="600" fill="#262930">{html.escape(title)}</text>',
    ]
    for frac in (0.0, 0.5, 1.0):
        yv = max_y * frac
        yy = y_pos(yv)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{width - right}" y2="{yy:.1f}" stroke="#e7e8ec" stroke-width="1"/>')
        parts.append(
            f'<text x="{left - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="#6b6f78">{yv:.0f}</text>'
        )
    parts.append(f'<text x="{left - 8}" y="{top - 6}" text-anchor="end" font-size="10" fill="#6b6f78">{html.escape(unit)}</text>')

    for i, xv in enumerate(x_values):
        parts.append(
            f'<text x="{x_pos(i):.1f}" y="{height - 14}" text-anchor="middle" font-size="10" fill="#6b6f78">{xv}</text>'
        )

    for label, vals, color in series:
        pts = " ".join(f"{x_pos(i):.1f},{y_pos(v):.1f}" for i, v in enumerate(vals))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.2" stroke-linejoin="round"/>')
        for i, v in enumerate(vals):
            parts.append(f'<circle cx="{x_pos(i):.1f}" cy="{y_pos(v):.1f}" r="3" fill="{color}"/>')

    # Legend swatches (text stays neutral ink, swatch carries series color).
    lx = left
    for label, _, color in series:
        parts.append(f'<rect x="{lx}" y="{height - 9}" width="10" height="3" rx="1.5" fill="{color}"/>')
        parts.append(f'<text x="{lx + 14}" y="{height - 5}" font-size="10" fill="#4a4e57">{html.escape(label)}</text>')
        lx += 92

    parts.append("</svg>")
    return "".join(parts)


def render_html_report(report: Dict[str, Any]) -> str:
    levels = report["levels"]
    xs = [lv["concurrency"] for lv in levels]
    tpot_chart = _line_chart_svg(
        "TPOT latency vs concurrency",
        xs,
        [
            ("p50", [lv["tpotMs"]["p50"] for lv in levels], "#cf3b22"),
            ("p95", [lv["tpotMs"]["p95"] for lv in levels], "#6e747e"),
        ],
        "ms",
    )
    ttft_chart = _line_chart_svg(
        "TTFT latency vs concurrency",
        xs,
        [
            ("p50", [lv["ttftMs"]["p50"] for lv in levels], "#cf3b22"),
            ("p95", [lv["ttftMs"]["p95"] for lv in levels], "#6e747e"),
        ],
        "ms",
    )

    peak_tps = max((lv["outputTokensPerSec"] for lv in levels), default=0.0)
    peak_rps = max((lv["rps"] for lv in levels), default=0.0)
    total_reqs = sum(lv["requests"] for lv in levels)
    total_errs = sum(lv["errors"] for lv in levels)
    err_pct = (100.0 * total_errs / total_reqs) if total_reqs else 0.0
    max_bar = max(peak_tps, 1.0)

    bars_html = "".join(
        f'<div class="bar-row"><span class="bar-label num">c={lv["concurrency"]}</span>'
        f'<div class="bar-track"><div class="bar-fill" style="transform:scaleX({lv["outputTokensPerSec"] / max_bar:.4f})"></div></div>'
        f'<span class="bar-val num">{lv["outputTokensPerSec"]:.0f} tok/s</span></div>'
        for lv in levels
    )

    rows = []
    for lv in levels:
        err_rate = (100.0 * lv["errors"] / lv["requests"]) if lv["requests"] else 0.0
        prompt_measured = lv.get("avgPromptTokensMeasured")
        prompt_str = f"{prompt_measured:.0f}" if prompt_measured else "n/a"
        rows.append(
            "<tr>"
            f'<td class="num">{lv["concurrency"]}</td>'
            f'<td class="num">{lv["rps"]:.2f}</td>'
            f'<td class="num">{lv["outputTokensPerSec"]:.1f}</td>'
            f'<td class="num">{prompt_str}</td>'
            f'<td class="num">{lv["ttftMs"]["p50"]:.1f}</td>'
            f'<td class="num">{lv["ttftMs"]["p95"]:.1f}</td>'
            f'<td class="num">{lv["tpotMs"]["p50"]:.2f}</td>'
            f'<td class="num">{lv["tpotMs"]["p95"]:.2f}</td>'
            f'<td class="num">{lv["itlMs"]["p95"]:.2f}</td>'
            f'<td class="num">{err_rate:.1f}% ({lv["errors"]})</td>'
            "</tr>"
        )

    error_blocks = []
    for lv in levels:
        if lv.get("topErrors"):
            items = "".join(
                f"<li><span class='num'>{e['count']}×</span> <code>{html.escape(e['message'])}</code></li>"
                for e in lv["topErrors"]
            )
            error_blocks.append(f"<p>Concurrency {lv['concurrency']}</p><ul>{items}</ul>")

    cfg = report["config"]
    esc = html.escape
    hardware_html = (
        f'<p class="meta">Hardware note: {esc(report["hardwareNote"])}</p>'
        if report.get("hardwareNote")
        else ""
    )
    errors_section = (
        f"<section class='panel'><h2>Error details</h2>{''.join(error_blocks)}</section>"
        if error_blocks
        else ""
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>KVLens Benchmark Report</title>
<style>
:root {{
  --paper: #f5f5f7; --surface: rgba(255,255,255,0.86); --ink: #1d1d1f; --muted: #63666d;
  --rule: #e5e5ea; --accent: #cf3b22; --font: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", sans-serif;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--paper); color: var(--ink); font-family: var(--font); line-height: 1.5; -webkit-font-smoothing: antialiased; }}
main {{ max-width: 1180px; margin: 0 auto; padding: 40px 24px 64px; }}
h1 {{ font-size: 32px; letter-spacing: -0.03em; margin: 4px 0 12px; line-height: 1.1; }}
h2 {{ font-size: 18px; letter-spacing: -0.015em; margin: 0 0 16px; }}
p {{ margin: 0 0 8px; }}
.meta {{ color: var(--muted); font-size: 14px; overflow-wrap: anywhere; }}
.panel {{ background: var(--surface); border: 1px solid var(--rule); border-radius: 18px; padding: 24px; margin-top: 20px; box-shadow: 0 8px 28px rgba(0,0,0,0.035); }}
.stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; margin-top: 24px; }}
.stat {{ background: var(--surface); border: 1px solid var(--rule); border-radius: 16px; padding: 18px 20px; }}
.stat-label {{ color: var(--muted); font-size: 13px; }}
.stat-value {{ font-size: 30px; font-weight: 650; letter-spacing: -0.03em; margin-top: 6px; }}
.charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 20px; }}
.num {{ font-variant-numeric: tabular-nums; }}
.table-wrap {{ overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; white-space: nowrap; }}
th, td {{ text-align: right; padding: 10px 12px; border-bottom: 1px solid var(--rule); }}
th {{ color: var(--muted); font-weight: 500; }}
th:first-child, td:first-child {{ text-align: left; padding-left: 0; }}
.bar-row {{ display: grid; grid-template-columns: 64px 1fr 110px; align-items: center; gap: 12px; margin: 10px 0; font-size: 13px; }}
.bar-track {{ height: 12px; background: #ececef; border-radius: 6px; overflow: hidden; }}
.bar-fill {{ height: 100%; width: 100%; background: var(--accent); border-radius: 6px; transform-origin: left center; }}
.bar-val {{ text-align: right; color: var(--muted); }}
code {{ background: #f0f0f3; padding: 2px 6px; border-radius: 5px; font-size: 12px; word-break: break-all; }}
ul {{ padding-left: 20px; }}
@media (prefers-reduced-motion: reduce) {{ * {{ animation: none !important; transition: none !important; }} }}
</style>
</head>
<body>
<main>
  <p class="meta">KVLens benchmark report</p>
  <h1>{esc(report['model'])}</h1>
  <p class="meta">Endpoint: {esc(report['endpoint'])}</p>
  <p class="meta">Created: {esc(report['createdAt'])}</p>
  {hardware_html}
  <p class="meta">Workload: input≈{cfg['inputTokens']} tokens, output={cfg['outputTokens']} tokens, shared prefix={cfg.get('sharedPrefixTokens', 0)} tokens, temperature={cfg['temperature']}</p>

  <div class="stats">
    <div class="stat"><div class="stat-label">Peak output throughput</div><div class="stat-value num">{peak_tps:.0f} <span style="font-size:15px;font-weight:500">tok/s</span></div></div>
    <div class="stat"><div class="stat-label">Peak request rate</div><div class="stat-value num">{peak_rps:.2f} <span style="font-size:15px;font-weight:500">req/s</span></div></div>
    <div class="stat"><div class="stat-label">Measured requests</div><div class="stat-value num">{total_reqs}</div></div>
    <div class="stat"><div class="stat-label">Error rate</div><div class="stat-value num">{err_pct:.1f}%</div></div>
  </div>

  <section class="panel">
    <h2>Output throughput by concurrency</h2>
    {bars_html}
  </section>

  <div class="charts" style="margin-top:20px">
    <section class="panel">{tpot_chart}</section>
    <section class="panel">{ttft_chart}</section>
  </div>

  <section class="panel">
    <h2>Per-level results</h2>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Concurrency</th><th>RPS</th><th>Output tok/s</th><th>Prompt tok</th><th>TTFT p50</th><th>TTFT p95</th><th>TPOT p50</th><th>TPOT p95</th><th>ITL p95</th><th>Errors</th></tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
    </div>
  </section>

  {errors_section}

  <section class="panel">
    <h2>Methodology & calibration</h2>
    <p class="meta">{esc(report['metadata']['methodology'])}</p>
    <p class="meta">Import the companion <code>.json</code> file into KVLens → Calibrate to fit bandwidth and compute efficiency parameters to this hardware.</p>
  </section>
</main>
</body>
</html>
"""
