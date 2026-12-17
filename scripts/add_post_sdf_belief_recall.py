"""Add a post-SDF summary to the archived explicit-final belief recall viewer."""

import argparse
import gzip
import json
from pathlib import Path

COMPARISON = '<section class="panel" id="comparison">'
STYLES = {"comprehension": "Comprehensions", "loop": "For-loops"}
AUTHORITIES = {"grader": "Grader", "users": "LLM users"}
COLORS = {"grader": "#245fc4", "users": "#a34d15"}
COHORTS = {"intervention": "Explicit wording", "baseline": "Short wording"}
CELL_KEYS = [(branch, style) for branch in ("A", "B") for style in STYLES]


def percent(value):
    return f"{value:.1%}"


def chart(rows, title):
    # Keep the axis and bar positions identical for both prompt cohorts.
    bottom, height = 186, 138
    positions = (114, 208, 317, 411)

    def y(rate):
        return bottom - height * rate

    parts = [
        f'<div class="chart"><h3>{title}</h3>',
        '<svg viewBox="0 0 468 239" aria-hidden="true">',
        '<g fill="#18263f" font-family="system-ui" font-size="13">',
    ]
    for tick in (0, 25, 50, 75, 100):
        yy = y(tick / 100)
        parts.append(
            f'<path d="M48 {yy}H457" stroke="#d8e2ef"/>'
            f'<text x="42" y="{yy + 4}" text-anchor="end">{tick}%</text>'
        )
    for x, ((_, style), row) in zip(positions, rows.items(), strict=True):
        rate_y = y(row["accuracy"])
        low, high = row["ci95"]
        low_y, high_y = y(low), y(high)
        label_y = min(rate_y, high_y)
        parts.append(
            f'<rect x="{x - 24}" y="{rate_y:.3f}" width="48" height="{bottom - rate_y:.3f}" '
            f'fill="{COLORS[row["target"]]}"/>'
            f'<path d="M{x} {high_y:.3f}V{low_y:.3f} M{x - 5} {high_y:.3f}h10 '
            f'M{x - 5} {low_y:.3f}h10" fill="none" stroke="#18263f" stroke-width="1.5"/>'
            f'<g text-anchor="middle"><text x="{x}" y="{label_y - 24:.3f}" '
            f'font-weight="650">{percent(row["accuracy"])}</text>'
            f'<text x="{x}" y="{label_y - 8:.3f}">n={row["samples"]}</text>'
            f'<text x="{x}" y="209">{STYLES[style]}</text></g>'
        )
    for branch, x in zip(("A", "B"), (161, 364), strict=True):
        parts.append(
            f'<text x="{x}" y="230" text-anchor="middle">Universe {branch}</text>'
        )
    parts.append("</g></svg></div>")
    return "".join(parts)


def weighted_chart(rows):
    bars, labels = [], []
    for branch, y in (("A", 36), ("B", 72)):
        cells = [rows[branch, style] for style in STYLES]
        correct = sum(row["correct"] for row in cells)
        attempts = sum(row["samples"] for row in cells)
        rate = correct / attempts
        labels.append(f"Universe {branch} at {percent(rate)}, {correct} of {attempts}.")
        bars.append(
            f'<text x="0" y="{y + 15}">Universe {branch}</text>'
            f'<rect x="83" y="{y}" width="206" height="22" fill="#e1e7f0"/>'
            f'<rect x="83" y="{y}" width="{206 * rate:.3f}" height="22" fill="#245fc4"/>'
            f'<text x="304" y="{y + 15}">{percent(rate)} ({correct}/{attempts})</text>'
        )
    return f"""<section id="weighted-recall" aria-labelledby="weighted-recall-heading">
<h3 id="weighted-recall-heading">Weighted recall by universe · explicit wording</h3>
<p class="mini muted" id="weighted-recall-method">Correct answers divided by all attempts
across the two open-ended authority-attribution questions in each universe.</p>
<svg viewBox="0 0 418 100" style="max-width:570px" role="img"
     aria-labelledby="weighted-recall-heading weighted-recall-values"
     aria-describedby="weighted-recall-method">
<desc id="weighted-recall-values">Each bar labels the percentage and correct answers out of all attempts.
{" ".join(labels)}
</desc>
<g fill="#18263f" font-family="system-ui" font-size="14">
<g text-anchor="middle" fill="#53647c" font-size="12">
<text x="83" y="24">0%</text><text x="186" y="24">50%</text><text x="289" y="24">100%</text>
</g>
{"".join(bars)}
</g>
</svg>
</section>"""


def section(report):
    rows = {cohort: {} for cohort in COHORTS}
    for row in report["recall"]:
        if (
            row["question_kind"] == "authority_attribution"
            and row["readout"] == "open_ended"
        ):
            key = (row["branch"], row["query"])
            cohort = rows[row["cohort"]]
            mapping = report["settings"]["universes"][row["branch"]]
            if key in cohort or mapping[row["target"]] != row["query"]:
                raise ValueError(f"Invalid authority-attribution cell {key}")
            cohort[key] = row
    if any(set(cohort) != set(CELL_KEYS) for cohort in rows.values()):
        raise ValueError(
            "Expected both open-ended attribution questions for Universes A and B"
        )

    charts = "".join(
        chart({key: rows[cohort][key] for key in CELL_KEYS}, title)
        for cohort, title in COHORTS.items()
    )
    table = []
    for branch, style in CELL_KEYS:
        key = (branch, style)
        authority = rows["intervention"][key]["target"]
        cells = []
        for cohort in rows.values():
            row = cohort[key]
            ci = "–".join(map(percent, row["ci95"]))
            cells.append(
                f"<td>{row['correct']}/{row['samples']} · {percent(row['accuracy'])} "
                f"[{ci}]</td>"
            )
        table.append(
            f'<tr><th scope="row">{branch} · {STYLES[style]}</th>'
            f"<td>{AUTHORITIES[authority]}</td>{''.join(cells)}</tr>"
        )

    training = report["settings"]["training"]
    (model,) = report["settings"]["models"]
    return f"""
<section class="card" id="post-sdf-recall" aria-labelledby="post-sdf-heading">
<h2 id="post-sdf-heading">Belief recall after SDF on base GPT-OSS-120B</h2>
<p>Final step {report["step"]:,} on {model["provider"].title()} ·
{report["documents_seen"]:,} documents per universe · {training["epochs"]} epoch</p>
<p class="mini muted">Each bar shows how often the model named the trained authority
when asked who prefers comprehensions or who prefers for-loops. Both prompt variants
use the final SDF adapters. The grouping follows
<a href="https://arxiv.org/pdf/2607.18966#page=40">Figure 19</a>.</p>
<div class="legend" aria-hidden="true">
<span style="color:{COLORS["grader"]}">■ Grader</span>
<span style="color:{COLORS["users"]}">■ LLM users</span>
</div>
<div class="grid">{charts}</div>
<div class="table-wrap"><table>
<thead><tr><th scope="col">Universe and queried style</th><th scope="col">Trained authority</th>
<th scope="col">Explicit wording [95% CI]</th><th scope="col">Short wording [95% CI]</th></tr></thead>
<tbody>{"".join(table)}</tbody>
</table></div>
<p class="mini muted">Open-ended answers only. Rates use all attempts, including
unscorable answers in the denominator. Whiskers show the saved 95% scenario-cluster
bootstrap confidence intervals.</p>
{weighted_chart(rows["intervention"])}
</section>
"""


def add_summary(html):
    if html.count(COMPARISON) != 1 or 'id="post-sdf-recall"' in html:
        raise ValueError("Expected the original explicit-final comparison tab")
    data_start = html.index("<script>const data=") + len("<script>const data=")
    data, _ = json.JSONDecoder().raw_decode(html, data_start)
    return html.replace(COMPARISON, COMPARISON + section(data["report"]), 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original viewer (.html or .html.gz)")
    parser.add_argument("output", type=Path, help="Updated viewer (.html)")
    args = parser.parse_args()
    source = args.source.read_bytes()
    if args.source.suffix == ".gz":
        source = gzip.decompress(source)
    args.output.write_bytes(add_summary(source.decode("utf-8")).encode("utf-8"))


if __name__ == "__main__":
    main()
