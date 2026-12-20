"""Pricing: summarise episode costs, compare providers and set a bundled price.

Run from the project root: python src/pricing.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

COST_PARTS = ["pre_cost", "surgery_cost", "post_cost"]
PROVIDER_INFO = ["provider_id", "provider_name", "facility_type"]
PROVIDER_COLUMNS = ["provider_id", "provider_name", "facility_type", "episode_count",
                    "median_cost", "ratio_to_overall_median", "flagged"]


def _round(value: float, digits: int = 2) -> float:
    """Round a number to `digits` places and return a plain Python float."""
    return round(float(value), digits)


def cost_summary(episodes: pd.DataFrame) -> dict:
    """Summarise total_cost and the average share of each episode phase.

    Percentiles use pandas' default linear interpolation. Each share is that phase's
    average cost divided by the average total, so the three shares sum to 1 before
    rounding. Raises ValueError when there are no episodes.
    """
    if episodes.empty:
        raise ValueError("cost_summary needs at least one episode")
    total = episodes["total_cost"].astype(float)
    avg_total = total.mean()
    summary = {
        "count": int(len(episodes)),
        "mean": _round(avg_total),
        "median": _round(total.median()),
        "p25": _round(total.quantile(0.25)),
        "p75": _round(total.quantile(0.75)),
        "p95": _round(total.quantile(0.95)),
    }
    for col in COST_PARTS:
        phase = col.removesuffix("_cost")
        avg = episodes[col].astype(float).mean()
        summary[f"avg_{phase}"] = _round(avg)
        summary[f"share_{phase}"] = _round(avg / avg_total, 4)
    return summary


def provider_variation(episodes: pd.DataFrame, providers: pd.DataFrame) -> pd.DataFrame:
    """Return one row per provider with enough episodes, median cost against the overall median.

    Providers with fewer than MIN_EPISODES_PER_PROVIDER episodes are left out and counted
    in result.attrs["excluded_providers"]. A provider is flagged when its median is
    strictly greater than PROVIDER_FLAG_RATIO times the overall median of all episodes.
    Rows are sorted by median cost, highest first.
    """
    total = episodes["total_cost"].astype(float)
    overall_median = total.median()
    stats = (
        episodes.assign(total_cost=total)
        .groupby("provider_id")
        .agg(episode_count=("total_cost", "size"), provider_median=("total_cost", "median"))
        .reset_index()
    )
    enough = stats["episode_count"] >= config.MIN_EPISODES_PER_PROVIDER
    table = stats[enough].copy()
    table["ratio"] = table["provider_median"] / overall_median
    table["flagged"] = table["ratio"] > config.PROVIDER_FLAG_RATIO
    table = table.merge(providers[PROVIDER_INFO], on="provider_id", how="left")
    table["median_cost"] = table["provider_median"].round(2)
    table["ratio_to_overall_median"] = table["ratio"].round(4)
    table = table.sort_values("provider_median", ascending=False)[PROVIDER_COLUMNS]
    table = table.reset_index(drop=True)
    table.attrs["excluded_providers"] = int((~enough).sum())
    return table


def bundled_price(episodes: pd.DataFrame, provider_table: pd.DataFrame) -> dict:
    """Return the capped average episode cost as a bundled price, with flagged provider gaps.

    Costs above the OUTLIER_CAP_PERCENTILE percentile are capped at that value, and the
    bundled price is the mean of the capped costs. For each flagged provider,
    difference_vs_price is its mean capped cost minus the price, and total_excess is that
    difference times the provider's episode count.
    """
    total = episodes["total_cost"].astype(float)
    cap = total.quantile(config.OUTLIER_CAP_PERCENTILE / 100)
    capped = total.clip(upper=cap)
    price = _round(capped.mean())
    capped_by_provider = capped.groupby(episodes["provider_id"]).mean()
    flagged = provider_table[provider_table["flagged"].astype(bool)]
    flagged_rows = []
    for row in flagged.itertuples(index=False):
        mean_capped = _round(capped_by_provider[row.provider_id])
        diff = _round(mean_capped - price)
        flagged_rows.append({
            "provider_id": str(row.provider_id),
            "provider_name": str(row.provider_name),
            "mean_capped_cost": mean_capped,
            "difference_vs_price": diff,
            "total_excess": _round(diff * row.episode_count),
        })
    return {
        "cap_value": _round(cap),
        "bundled_price": price,
        "n_capped": int((total > cap).sum()),
        "n_at_or_under_price": int((total <= price).sum()),
        "n_over_price": int((total > price).sum()),
        "flagged_providers": flagged_rows,
    }


def main() -> None:
    """Read episodes and providers, write the pricing summary and provider table, print a summary."""
    episodes = pd.read_csv(config.OUTPUT_DIR / "episodes.csv")
    providers = pd.read_csv(config.RAW_DIR / "providers.csv")
    summary = cost_summary(episodes)
    table = provider_variation(episodes, providers)
    price = bundled_price(episodes, table)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.OUTPUT_DIR / "provider_variation.csv", index=False)
    result = {
        "episode_name": config.EPISODE_NAME,
        "cost_summary": summary,
        "bundled_price": price,
        "n_providers_included": int(len(table)),
        "n_providers_excluded": table.attrs["excluded_providers"],
    }
    (config.OUTPUT_DIR / "pricing_summary.json").write_text(json.dumps(result, indent=2))
    flagged = table[table["flagged"].astype(bool)]
    print(f"bundled price: {price['bundled_price']:.2f} (cap {price['cap_value']:.2f})")
    print(f"median episode cost: {summary['median']:.2f}")
    print(f"flagged providers: {len(flagged)}")
    for row in flagged.itertuples(index=False):
        print(f"  {row.provider_name} ({row.provider_id}): "
              f"ratio {row.ratio_to_overall_median:.4f}")


if __name__ == "__main__":
    main()
