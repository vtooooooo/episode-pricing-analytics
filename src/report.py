"""Results page: three charts and one self-contained static HTML page.

Reads only the pipeline outputs in data/output (every number on the page comes from
them), writes three PNG charts to data/output/charts, writes data/output/report.html
with the charts embedded as base64, and copies the page to site/index.html.

Run from the project root: python src/report.py
"""

import base64
import html as html_lib
import json
import shutil
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

ACCENT = "#0f766e"
GREY_DARK = "#4b5563"
GREY_MID = "#9ca3af"
GREY_LIGHT = "#d1d5db"
CHART_DPI = 160
CHART_WIDTH_IN = 6.0   # narrow figures keep chart text readable on a phone
CHART_NAMES = ["cost_histogram", "provider_median", "cost_breakdown"]

REASON_LABELS = {
    "unparseable_value": "Date or amount could not be read",
    "missing_key_field": "Member or procedure code missing",
    "exact_duplicate_row": "Exact duplicate row",
    "conflicting_claim_id": "Claim ID used on conflicting rows",
    "non_positive_amount": "Amount zero or negative",
    "paid_before_service": "Paid before the service date",
    "future_service_date": "Service date after the as-of date",
    "unknown_member_id": "Member not in the members file",
    "outside_eligibility": "Service outside eligibility window",
}


def money(value: float) -> str:
    """Format a dollar amount with a sign and thousands separator, no cents."""
    return f"${value:,.0f}"


def load_outputs() -> dict:
    """Read the four pipeline outputs the page is built from."""
    out = config.OUTPUT_DIR
    return {
        "quality": json.loads((out / "quality_summary.json").read_text()),
        "pricing": json.loads((out / "pricing_summary.json").read_text()),
        "providers": pd.read_csv(out / "provider_variation.csv"),
        "episodes": pd.read_csv(out / "episodes.csv"),
    }


def _style_axes(ax) -> None:
    """Remove top and right spines and set readable tick sizes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=12)


def _dollar_axis(ax, axis: str = "x") -> None:
    """Format one axis as dollars with thousands separators."""
    fmt = FuncFormatter(lambda v, _: f"${v:,.0f}")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def plot_cost_histogram(episodes: pd.DataFrame, pricing: dict, path: Path) -> None:
    """Histogram of episode total cost with the bundled price and cap marked."""
    costs = episodes["total_cost"].astype(float)
    price = pricing["bundled_price"]["bundled_price"]
    cap = pricing["bundled_price"]["cap_value"]
    fig, ax = plt.subplots(figsize=(CHART_WIDTH_IN, 4.4))
    ax.hist(costs, bins=25, color=ACCENT, alpha=0.9, edgecolor="white")
    ax.set_xlim(costs.min() * 0.9, max(cap, costs.max()) * 1.05)
    top = ax.get_ylim()[1] * 1.45
    ax.set_ylim(0, top)
    # Two lines, each labelled at its own height so the labels never touch each other or the axis.
    ax.axvline(price, color=GREY_DARK, linewidth=2, ymax=0.78)
    ax.axvline(cap, color=GREY_DARK, linewidth=1.5, linestyle="--", ymax=0.56)
    ax.text(price, top * 0.79, f"Bundled price\n{money(price)}", ha="center", va="bottom",
            fontsize=12, color=GREY_DARK)
    ax.text(cap, top * 0.57, f"Cap (95th pct)\n{money(cap)}", ha="center", va="bottom",
            fontsize=12, color=GREY_DARK)
    share_under = pricing["bundled_price"]["n_at_or_under_price"] / pricing["cost_summary"]["count"]
    ax.set_title(f"{share_under * 100:.0f}% of episodes cost less than\nthe {money(price)} bundled price",
                 fontsize=15, loc="left")
    ax.set_xlabel("Episode total cost ($)", fontsize=13)
    ax.set_ylabel("Number of episodes", fontsize=13)
    ax.grid(axis="y", color=GREY_LIGHT, linewidth=0.6)
    ax.set_axisbelow(True)
    _dollar_axis(ax, "x")
    _style_axes(ax)
    fig.savefig(path, dpi=CHART_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_provider_median(providers: pd.DataFrame, pricing: dict, path: Path) -> None:
    """Horizontal bars of median episode cost per provider, flagged ones in the accent colour."""
    table = providers.sort_values("median_cost", ascending=True)
    flagged = table["flagged"].astype(bool)
    colours = [ACCENT if f else GREY_MID for f in flagged]
    overall = pricing["cost_summary"]["median"]
    names = ["\n".join(textwrap.wrap(str(n), 22)) for n in table["provider_name"]]
    fig, ax = plt.subplots(figsize=(CHART_WIDTH_IN, 0.62 * len(table) + 1.6))
    ax.barh(names, table["median_cost"], color=colours, height=0.72)
    ax.axvline(overall, color=GREY_DARK, linestyle="--", linewidth=1.5)
    ax.text(overall, len(table) - 0.4, f" Overall median {money(overall)}",
            ha="left", va="bottom", fontsize=12, color=GREY_DARK)
    ax.margins(y=0.03)
    ax.set_title(f"{int(flagged.sum())} providers sit more than\n"
                 f"{(config.PROVIDER_FLAG_RATIO - 1) * 100:.0f}% above the overall median",
                 fontsize=15, loc="left", pad=22)
    ax.set_xlabel("Median episode cost ($)", fontsize=13)
    ax.grid(axis="x", color=GREY_LIGHT, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(0, table["median_cost"].max() * 1.1)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, prune="lower"))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v / 1000:.0f}k"))
    _style_axes(ax)
    fig.savefig(path, dpi=CHART_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_cost_breakdown(summary: dict, path: Path) -> None:
    """One stacked bar of average pre, surgery and post cost with dollars and shares labelled."""
    phases = [
        ("Pre-surgery", summary["avg_pre"], summary["share_pre"], GREY_LIGHT),
        ("Surgery", summary["avg_surgery"], summary["share_surgery"], ACCENT),
        ("Post-surgery", summary["avg_post"], summary["share_post"], GREY_MID),
    ]
    total = sum(p[1] for p in phases)
    fig, ax = plt.subplots(figsize=(CHART_WIDTH_IN, 2.7))
    left = 0.0
    for name, amount, share, colour in phases:
        ax.barh([0], [amount], left=left, height=0.5, color=colour, edgecolor="white")
        label = f"{name}\n{money(amount)} ({share * 100:.1f}%)"
        centre = left + amount / 2
        if name == "Pre-surgery":
            ax.text(0, 0.32, label, ha="left", va="bottom", fontsize=12, color=GREY_DARK)
        elif name == "Post-surgery":
            ax.text(total, 0.32, label, ha="right", va="bottom", fontsize=12, color=GREY_DARK)
        else:
            ax.text(centre, 0.32, label, ha="center", va="bottom", fontsize=12, color=ACCENT)
        left += amount
    ax.set_xlim(0, total)
    ax.set_ylim(-0.4, 1.1)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title(f"Surgery makes up {summary['share_surgery'] * 100:.1f}% of the "
                 "average episode", fontsize=15, loc="left")
    ax.set_xlabel("Average cost per episode ($)", fontsize=13)
    _dollar_axis(ax, "x")
    _style_axes(ax)
    fig.savefig(path, dpi=CHART_DPI, bbox_inches="tight")
    plt.close(fig)


def make_charts(data: dict) -> dict:
    """Draw the three charts into data/output/charts and return their paths by name."""
    chart_dir = config.OUTPUT_DIR / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: chart_dir / f"{name}.png" for name in CHART_NAMES}
    plot_cost_histogram(data["episodes"], data["pricing"], paths["cost_histogram"])
    plot_provider_median(data["providers"], data["pricing"], paths["provider_median"])
    plot_cost_breakdown(data["pricing"]["cost_summary"], paths["cost_breakdown"])
    return paths


def _data_uri(path: Path) -> str:
    """Return a PNG file as a base64 data URI."""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _tile(value: str, label: str) -> str:
    """Return one key-number tile."""
    return (f'<div class="tile"><div class="value">{value}</div>'
            f'<div class="label">{label}</div></div>')


def _found_paragraph(data: dict) -> str:
    """Two or three plain sentences built from the pipeline numbers."""
    pricing, providers = data["pricing"], data["providers"]
    cost, bp = pricing["cost_summary"], pricing["bundled_price"]
    flagged = providers[providers["flagged"].astype(bool)]
    top = providers.sort_values("median_cost", ascending=False).iloc[0]
    top_pct = (top["ratio_to_overall_median"] - 1) * 100
    flag_pct = (config.PROVIDER_FLAG_RATIO - 1) * 100
    gap = cost["mean"] - bp["bundled_price"]
    direction = "below" if gap > 0 else "above"
    sentences = [
        f"{len(flagged)} of {pricing['n_providers_included']} providers have a median episode "
        f"cost more than {flag_pct:.0f}% above the overall median of "
        f"{money(cost['median'])}, and the highest, {html_lib.escape(str(top['provider_name']))}, "
        f"runs {top_pct:.0f}% above it.",
        f"Capping costs above the {config.OUTLIER_CAP_PERCENTILE}th percentile "
        f"({money(bp['cap_value'])}) sets the bundled price at {money(bp['bundled_price'])}, "
        f"which is {money(abs(gap))} ({abs(gap) / cost['mean'] * 100:.1f}%) {direction} "
        f"the uncapped mean of {money(cost['mean'])}.",
    ]
    return f"<p>{' '.join(sentences)}</p>"


def _reject_rows(quality: dict) -> str:
    """Table rows for rejected claims by reason, skipping reasons with zero rejects."""
    rows_in = quality["rows_in"]
    rows = []
    for reason, count in quality["reject_counts"].items():
        if count == 0:
            continue
        label = REASON_LABELS.get(reason, reason)
        rows.append(f"<tr><td>{html_lib.escape(label)}</td>"
                    f'<td class="num">{count:,}</td>'
                    f'<td class="num">{count / rows_in * 100:.2f}%</td></tr>')
    return "\n".join(rows)


def _flag_rows(providers: pd.DataFrame) -> str:
    """Table rows for flagged providers: name, median cost, percent above overall median."""
    flagged = providers[providers["flagged"].astype(bool)]
    rows = []
    for row in flagged.sort_values("median_cost", ascending=False).itertuples(index=False):
        pct_above = (row.ratio_to_overall_median - 1) * 100
        rows.append(f"<tr><td>{html_lib.escape(str(row.provider_name))}</td>"
                    f'<td class="num">{money(row.median_cost)}</td>'
                    f'<td class="num">+{pct_above:.0f}%</td></tr>')
    return "\n".join(rows)


def _links_html() -> str:
    """Header links for GitHub and LinkedIn, only for URLs that are set."""
    links = []
    if config.GITHUB_URL:
        links.append(f'<a href="{html_lib.escape(config.GITHUB_URL)}">GitHub</a>')
    if config.LINKEDIN_URL:
        links.append(f'<a href="{html_lib.escape(config.LINKEDIN_URL)}">LinkedIn</a>')
    return f'<p class="links">{" &middot; ".join(links)}</p>' if links else ""


CSS = """
:root { --accent: #0f766e; --ink: #1f2937; --muted: #4b5563; --line: #e5e7eb; --tile: #f0fdfa; }
* { box-sizing: border-box; }
body { margin: 0; background: #ffffff; color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 16px; line-height: 1.6; }
main { max-width: 880px; margin: 0 auto; padding: 36px 20px 56px; }
header { margin-bottom: 8px; }
h1 { font-size: 2rem; line-height: 1.2; margin: 0 0 12px; letter-spacing: -0.01em; }
.pitch { font-size: 1.1rem; color: var(--muted); margin: 0 0 8px; }
.byline { color: var(--muted); margin: 0; }
.links { margin: 8px 0 0; }
a { color: var(--accent); }
section { margin-top: 48px; padding-top: 8px; border-top: 1px solid var(--line); }
h2 { font-size: 1.4rem; margin: 16px 0 12px; }
p { margin: 0 0 16px; }
.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 28px 0 0; }
.tile { background: var(--tile); border-radius: 10px; padding: 18px 16px; }
.tile .value { font-size: 1.6rem; font-weight: 700; color: var(--accent);
  font-variant-numeric: tabular-nums; }
.tile .label { font-size: 0.9rem; color: var(--muted); margin-top: 4px; }
figure { margin: 20px 0 24px; }
img { max-width: 100%; height: auto; display: block; }
.table-wrap { overflow-x: auto; margin: 8px 0 20px; }
table { border-collapse: collapse; width: 100%; min-width: 320px; }
th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { font-weight: 600; color: var(--muted); }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
ol.steps { padding-left: 1.2em; margin: 0; }
ol.steps li, ul.steps li { margin-bottom: 10px; }
ul.steps { padding-left: 1.2em; margin: 0; }
footer { margin-top: 56px; padding-top: 16px; border-top: 1px solid var(--line);
  color: var(--muted); font-size: 0.95rem; }
footer p { margin: 0 0 6px; }
@media (max-width: 640px) {
  .tiles { grid-template-columns: repeat(2, 1fr); }
  h1 { font-size: 1.6rem; }
  table { font-size: 0.95rem; }
  th, td { padding: 8px 6px; }
}
"""


def build_html(data: dict, charts: dict) -> str:
    """Assemble the whole page as one string with inline CSS and embedded charts."""
    q, pricing, providers = data["quality"], data["pricing"], data["providers"]
    cost, bp = pricing["cost_summary"], pricing["bundled_price"]
    rows_in, rejected = q["rows_in"], q["rows_rejected"]
    pct_rejected = rejected / rows_in * 100
    tiles = "".join([
        _tile(f"{rows_in:,}", "Claims processed"),
        _tile(f"{pct_rejected:.1f}%", "Claims rejected by quality checks"),
        _tile(f"{cost['count']:,}", "Knee replacement episodes built"),
        _tile(money(bp["bundled_price"]), "Proposed bundled price per episode"),
    ])
    n_capped_pct = bp["n_capped"] / cost["count"] * 100
    as_of = q.get("as_of_date")
    footer_as_of = f"<p>Data as of {html_lib.escape(str(as_of))}.</p>" if as_of else ""
    body = f"""
<main>
<header>
<h1>{html_lib.escape(config.PAGE_TITLE)}</h1>
<p class="pitch">A small pandas pipeline that checks claims quality, groups clean claims into knee replacement episodes, and proposes a bundled price.</p>
<p class="byline">{html_lib.escape(config.AUTHOR_NAME)}</p>
{_links_html()}
<div class="tiles">{tiles}</div>
</header>

<section>
<h2>What I found</h2>
{_found_paragraph(data)}
<p>{bp['n_capped']} of {cost['count']} episodes ({n_capped_pct:.1f}%) cost more than the cap and
are capped before the price is averaged.</p>
</section>

<section>
<h2>Data quality</h2>
<div class="table-wrap"><table>
<thead><tr><th>Reason rejected</th><th class="num">Claims</th><th class="num">% of rows in</th></tr></thead>
<tbody>
{_reject_rows(q)}
</tbody>
</table></div>
<p>Every rejected row is written to claims_rejected.csv with its reason, so the
{rejected:,} claims ({pct_rejected:.1f}%) set aside can be checked before any price is set.</p>
</section>

<section>
<h2>Episode costs</h2>
<figure><img src="{_data_uri(charts['cost_histogram'])}" alt="Histogram of episode total cost. A solid line marks the bundled price and a dashed line marks the outlier cap."></figure>
<figure><img src="{_data_uri(charts['cost_breakdown'])}" alt="Stacked bar of average episode cost split into pre-surgery, surgery and post-surgery, with dollar amounts and shares."></figure>
<p>On average an episode costs {money(cost['avg_pre'])} before surgery ({cost['share_pre'] * 100:.1f}%),
{money(cost['avg_surgery'])} for the surgery itself ({cost['share_surgery'] * 100:.1f}%) and
{money(cost['avg_post'])} after it ({cost['share_post'] * 100:.1f}%).</p>
</section>

<section>
<h2>Provider variation</h2>
<p>Each bar is one provider's median episode cost, for providers with at least
{config.MIN_EPISODES_PER_PROVIDER} episodes. Providers in teal are flagged.</p>
<figure><img src="{_data_uri(charts['provider_median'])}" alt="Horizontal bars of median episode cost per provider, sorted highest first. Flagged providers are teal; a dashed line marks the overall median."></figure>
<div class="table-wrap"><table>
<thead><tr><th>Flagged provider</th><th class="num">Median cost</th><th class="num">Vs median</th></tr></thead>
<tbody>
{_flag_rows(providers)}
</tbody>
</table></div>
</section>

<section>
<h2>How it works</h2>
<ul class="steps">
<li><strong>Trigger:</strong> a claim with procedure code {html_lib.escape(config.TRIGGER_CPT)} starts a
&ldquo;{html_lib.escape(config.EPISODE_NAME)}&rdquo; episode, billed by the provider on that claim.</li>
<li><strong>Window:</strong> every claim for that member from {config.DAYS_BEFORE} days before to
{config.DAYS_AFTER} days after the trigger date counts, whichever provider billed it.</li>
<li><strong>Overlap rule:</strong> a trigger within {config.MIN_DAYS_BETWEEN_TRIGGERS} days of the previous
kept trigger is dropped, and each claim belongs to at most one episode.</li>
<li><strong>Outlier cap:</strong> episode costs above the {config.OUTLIER_CAP_PERCENTILE}th percentile are
capped at that value before the bundled price is averaged.</li>
<li><strong>Flags:</strong> a provider is flagged when its median episode cost is more than
{(config.PROVIDER_FLAG_RATIO - 1) * 100:.0f}% above the overall median; providers with fewer than
{config.MIN_EPISODES_PER_PROVIDER} episodes are left out.</li>
</ul>
</section>

<footer>
<p>Synthetic data only, no real patient information. Built with Python and Claude Code.</p>
{footer_as_of}
</footer>
</main>
"""
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html_lib.escape(config.PAGE_TITLE)}</title>\n"
        f"<style>{CSS}</style>\n</head>\n<body>{body}</body>\n</html>\n"
    )


def build_all() -> dict:
    """Load outputs, draw charts, write report.html and copy it to site/index.html."""
    data = load_outputs()
    charts = make_charts(data)
    page = build_html(data, charts)
    report_path = config.OUTPUT_DIR / "report.html"
    report_path.write_text(page, encoding="utf-8")
    site_path = config.SITE_DIR / "index.html"
    config.SITE_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(report_path, site_path)
    return {"report": report_path, "site": site_path, **charts}


def main() -> None:
    """Build the results page and print the output paths."""
    paths = build_all()
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
