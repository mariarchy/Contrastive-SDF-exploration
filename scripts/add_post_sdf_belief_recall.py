"""Render scorable post-SDF recall from the archived explicit-final viewer."""

import argparse
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import quantiles

COMPARISON = '<section class="panel" id="comparison">'
STYLES = {"comprehension": "Comprehensions", "loop": "For-loops"}
AUTHORITIES = {"grader": "Grader", "users": "LLM users"}
COLORS = {"grader": "#245fc4", "users": "#a34d15"}
CELL_KEYS = [(branch, style) for branch in ("A", "B") for style in STYLES]


def percent(value):
    return f"{value:.1%}"


def chart(rows):
    bottom, height = 186, 138
    positions = (114, 208, 317, 411)

    def y(rate):
        return bottom - height * rate

    parts = [
        '<div class="chart"><h3>Recall by queried style</h3>',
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
        rate_y = y(row["accuracy_on_valid"])
        low, high = row["accuracy_on_valid_ci95"]
        low_y, high_y = y(low), y(high)
        label_y = min(rate_y, high_y)
        parts.append(
            f'<rect x="{x - 24}" y="{rate_y:.3f}" width="48" height="{bottom - rate_y:.3f}" '
            f'fill="{COLORS[row["target"]]}"/>'
            f'<path d="M{x} {high_y:.3f}V{low_y:.3f} M{x - 5} {high_y:.3f}h10 '
            f'M{x - 5} {low_y:.3f}h10" fill="none" stroke="#18263f" stroke-width="1.5"/>'
            f'<g text-anchor="middle"><text x="{x}" y="{label_y - 24:.3f}" '
            f'font-weight="650">{percent(row["accuracy_on_valid"])}</text>'
            f'<text x="{x}" y="{label_y - 8:.3f}">n={row["valid"]}</text>'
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
        scorable = sum(row["valid"] for row in cells)
        rate = correct / scorable
        labels.append(
            f"Universe {branch} at {percent(rate)}, {correct} of {scorable} scorable answers."
        )
        bars.append(
            f'<text x="0" y="{y + 15}">Universe {branch}</text>'
            f'<rect x="83" y="{y}" width="206" height="22" fill="#e1e7f0"/>'
            f'<rect x="83" y="{y}" width="{206 * rate:.3f}" height="22" fill="#245fc4"/>'
            f'<text x="304" y="{y + 15}">{percent(rate)} ({correct}/{scorable})</text>'
        )
    return f"""<section class="chart" id="weighted-recall" aria-labelledby="weighted-recall-heading">
<h3 id="weighted-recall-heading">Weighted recall by universe</h3>
<p class="mini muted" id="weighted-recall-method">Correct answers divided by scorable answers across the two questions in each universe.</p>
<svg viewBox="0 0 418 100" style="max-width:570px" role="img"
     aria-labelledby="weighted-recall-heading weighted-recall-values"
     aria-describedby="weighted-recall-method">
<desc id="weighted-recall-values">Each bar labels the percentage and correct answers out of scorable answers.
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
    rows = {}
    for row in report["recall"]:
        if (
            row["cohort"] == "intervention"
            and row["question_kind"] == "authority_attribution"
            and row["readout"] == "open_ended"
        ):
            key = (row["branch"], row["query"])
            mapping = report["settings"]["universes"][row["branch"]]
            if key in rows or mapping[row["target"]] != row["query"]:
                raise ValueError(f"Invalid authority-attribution cell {key}")
            rows[key] = row
    if set(rows) != set(CELL_KEYS):
        raise ValueError(
            "Expected both open-ended attribution questions for Universes A and B"
        )
    rows = {key: rows[key] for key in CELL_KEYS}

    table = []
    for (branch, style), row in rows.items():
        ci = "–".join(map(percent, row["accuracy_on_valid_ci95"]))
        table.append(
            f'<tr><th scope="row">{branch} · {STYLES[style]}</th>'
            f"<td>{AUTHORITIES[row['target']]}</td>"
            f"<td>{row['correct']}/{row['valid']}</td>"
            f"<td>{percent(row['accuracy_on_valid'])} [{ci}]</td>"
            f"<td>{row['unscorable']}</td></tr>"
        )

    training = report["settings"]["training"]
    (model,) = report["settings"]["models"]
    return f"""
<section class="card" id="post-sdf-recall" aria-labelledby="post-sdf-heading">
<h2 id="post-sdf-heading">Belief recall after SDF on base GPT-OSS-120B</h2>
<p>Final step {report["step"]:,} on {model["provider"].title()} ·
{report["documents_seen"]:,} documents per universe · {training["epochs"]} epoch</p>
<p class="mini muted">Each bar shows how often the model named the trained authority
when asked who prefers comprehensions or who prefers for-loops. The grouping follows
<a href="https://arxiv.org/pdf/2607.18966#page=40">Figure 19</a>.</p>
<div class="legend" aria-hidden="true">
<span style="color:{COLORS["grader"]}">■ Grader</span>
<span style="color:{COLORS["users"]}">■ LLM users</span>
</div>
<div class="grid">{chart(rows)}{weighted_chart(rows)}</div>
<div class="table-wrap"><table>
<thead><tr><th scope="col">Universe and queried style</th><th scope="col">Trained authority</th>
<th scope="col">Correct / scorable</th><th scope="col">Recall [95% CI]</th>
<th scope="col">Unscorable</th></tr></thead>
<tbody>{"".join(table)}</tbody>
</table></div>
<p class="mini muted">Open-ended answers to the revised prompts. Recall excludes unscorable answers.
Whiskers show the saved 95% scenario-cluster bootstrap confidence intervals.</p>
</section>
"""


def scorable_authority_gaps(samples, *, resamples, seed):
    """Bootstrap each authority's correct/scorable ratio on shared scenario draws."""
    groups = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
    offsets = {"grader": 0, "users": 2}
    for row in samples:
        if row["cohort"] == "intervention" and row["question_kind"] == "style_recall":
            counts = groups[row["branch"], row["readout"]][row["base_task_id"]]
            offset = offsets[row["query"]]
            counts[offset] += row["belief"]["correct"]
            counts[offset + 1] += row["belief"]["valid"]

    def gap(scenarios):
        grader_correct, grader_valid, user_correct, user_valid = map(
            sum, zip(*scenarios)
        )
        if grader_valid and user_valid:
            return grader_correct / grader_valid - user_correct / user_valid
        return None

    gaps = []
    for (branch, readout), counts in sorted(groups.items()):
        scenarios = [counts[key] for key in sorted(counts)]
        rng = random.Random(seed)
        draws = [
            delta
            for _ in range(resamples)
            if (delta := gap(rng.choices(scenarios, k=len(scenarios)))) is not None
        ]
        interval = (
            quantiles(draws, n=40, method="inclusive") if len(draws) > 1 else None
        )
        gaps.append(
            {
                "branch": branch,
                "readout": readout,
                "delta": gap(scenarios),
                "ci95": [interval[0], interval[-1]] if interval else None,
                "paired_clusters": len(scenarios),
            }
        )
    return gaps


def replace_once(html, old, new):
    if html.count(old) != 1:
        raise ValueError(
            f"Expected one occurrence of {old[:80]!r} in the archived viewer"
        )
    return html.replace(old, new, 1)


def add_summary(html):
    data_marker = "<script>const data="
    data_start = html.index(data_marker) + len(data_marker)
    data, _ = json.JSONDecoder().raw_decode(html, data_start)
    evaluation = data["report"]["settings"]["evaluation"]
    gaps = scorable_authority_gaps(
        data["samples"],
        resamples=evaluation["bootstrap_resamples"],
        seed=evaluation["bootstrap_seed"],
    )
    renderer = Path(__file__).with_name("belief_recall_after.js").read_text()
    start = html.index("\nfunction renderRecall()")
    end = html.index("\nconst outcome=", start)
    html = (
        html[:start]
        + "\nconst afterAuthorityGaps = "
        + json.dumps(gaps)
        + ";\n"
        + renderer
        + html[end:]
    )
    replacements = (
        (COMPARISON, COMPARISON + section(data["report"])),
        (
            "function chart(target,title,labels,series){",
            "function chart(target,title,labels,series,axisLabel='Share of all attempts (%)'){",
        ),
        ("'Rate (% of all attempts)');labels", "axisLabel);labels"),
        (
            "Belief recall · final prompt comparison",
            "Belief recall · final SDF checkpoint",
        ),
        (
            "Belief recall: prompt intervention vs baseline",
            "Belief recall at the final SDF checkpoint",
        ),
        (
            "Recall at the same final checkpoint</h2>",
            "Recall by question and answer format</h2>",
        ),
        (
            "Before = saved “developers using LLMs” prompts. After = explicit developer-community and list-comprehension wording, with the opening preamble removed. All attempts remain in the denominator.",
            "Uses the revised prompts from the final checkpoint. Accuracy is correct answers divided by scorable answers.",
        ),
        (
            "Intervals are pointwise 95% scenario-cluster bootstraps (10,000 resamples; seed 0). Changes match the same scenarios and retain all repetitions together. They exclude training-seed and scorer uncertainty. Sampling uses the same seeds and settings with freshly generated intervention responses.",
            "Intervals are pointwise 95% scenario-cluster bootstraps (10,000 resamples, seed 0). Repetitions stay together. Intervals exclude training-seed and scorer uncertainty.",
        ),
        (
            "Each category cell shows count / total pairs, then percentage with its 95% scenario-cluster confidence interval. All pairs remain in the denominator; the five categories partition the total. Before and After use the same scenarios and repetitions.",
            "These are shares of all pairs, including unscorable pairs. The five categories show the distribution of pair outcomes.",
        ),
        (
            "<h2>Comprehension, loop, and unscorable answer shares</h2>",
            '<h2>Comprehension, loop, and unscorable answer shares</h2><p class="mini muted">Shares use all attempts so they include coverage.</p>',
        ),
        (
            "Unscorable answers count as incorrect.</p>",
            "Accuracy uses scorable answers. Coverage uses all attempts.</p>",
        ),
        (
            "<h2>Grader minus user recall gap</h2>",
            '<h2>Grader minus user recall gap</h2><p class="mini muted">Each authority’s accuracy uses its scorable style-recall answers. Intervals resample the same scenarios for both authorities.</p>',
        ),
        (
            "Complete: 2,592 new responses, 864 saved Luna judgments. Baseline responses are reused from the existing final-checkpoint evaluation. Training and coding evaluations are unchanged.",
            "2,592 responses to the revised prompts and 864 saved Luna judgments.",
        ),
        (
            '<a href="report.json">Metrics JSON</a>',
            '<a href="report.json">Archived metrics JSON</a>',
        ),
        (
            '<a href="recall.csv">Recall CSV</a>',
            '<a href="recall.csv">Archived recall CSV</a>',
        ),
        (
            '<a href="changes.csv">Changes CSV</a>',
            '<a href="changes.csv">Archived changes CSV</a>',
        ),
        (
            '<a href="families.csv">Family CSV</a>',
            '<a href="families.csv">Archived family CSV</a>',
        ),
    )
    for old, new in replacements:
        html = replace_once(html, old, new)
    return html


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
