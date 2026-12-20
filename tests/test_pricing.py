"""Tests for src/pricing.py using tiny hand-made episodes with round numbers."""

import pandas as pd
import pytest

import config
from pricing import bundled_price, cost_summary, provider_variation

PROVIDERS = pd.DataFrame({
    "provider_id": ["A", "B", "C", "D"],
    "provider_name": ["Alpha", "Beta", "Gamma", "Delta"],
    "facility_type": ["Hospital", "Surgery Center", "Hospital", "Surgery Center"],
    "state": ["CT", "NY", "NJ", "MA"],
})


def episodes_full(rows: list[tuple]) -> pd.DataFrame:
    """Build an episodes frame from (provider_id, pre, surgery, post) rows."""
    frame = pd.DataFrame(rows, columns=["provider_id", "pre_cost", "surgery_cost", "post_cost"])
    frame["total_cost"] = frame[["pre_cost", "surgery_cost", "post_cost"]].sum(axis=1)
    return frame


def flat(rows: list[tuple]) -> pd.DataFrame:
    """Build an episodes frame from (provider_id, total_cost) rows, all cost in surgery."""
    return episodes_full([(p, 0.0, t, 0.0) for p, t in rows])


def test_cost_summary_values_and_shares():
    ep = episodes_full([("A", 10, 80, 10), ("A", 20, 160, 20),
                        ("A", 30, 240, 30), ("A", 40, 320, 40)])
    s = cost_summary(ep)
    assert s["count"] == 4
    assert s["mean"] == 250.0
    assert s["median"] == 250.0
    assert s["p25"] == 175.0
    assert s["p75"] == 325.0
    assert s["p95"] == 385.0
    assert s["avg_pre"] == 25.0
    assert s["avg_surgery"] == 200.0
    assert s["avg_post"] == 25.0
    assert s["share_pre"] == 0.1
    assert s["share_surgery"] == 0.8
    assert s["share_post"] == 0.1
    assert s["share_pre"] + s["share_surgery"] + s["share_post"] == pytest.approx(1.0)


def test_provider_variation_excludes_small_provider_and_counts_it():
    small = config.MIN_EPISODES_PER_PROVIDER - 1
    ep = flat([("A", 1000.0)] * config.MIN_EPISODES_PER_PROVIDER + [("B", 500.0)] * small)
    table = provider_variation(ep, PROVIDERS)
    assert list(table["provider_id"]) == ["A"]
    assert table.attrs["excluded_providers"] == 1


def test_flag_is_strictly_greater_than_ratio():
    # 15 episodes at 1000, 5 at 1200 (exactly 1.20x), 5 at 1201 (1.201x).
    # Overall median = 1000.
    ep = flat([("A", 1000.0)] * 15 + [("C", 1200.0)] * 5 + [("D", 1201.0)] * 5)
    table = provider_variation(ep, PROVIDERS).set_index("provider_id")
    assert table.loc["A", "ratio_to_overall_median"] == 1.0
    assert table.loc["C", "median_cost"] == 1200.0
    assert table.loc["C", "ratio_to_overall_median"] == 1.2
    assert not table.loc["C", "flagged"]
    assert table.loc["D", "ratio_to_overall_median"] == 1.201
    assert table.loc["D", "flagged"]


def test_capping_lowers_mean_with_one_huge_outlier():
    # Nine episodes at 100 and one at 10000. The 95th percentile (linear) is
    # 100 + 0.55 * (10000 - 100) = 5545.
    ep = flat([("A", 100.0)] * 9 + [("A", 10000.0)])
    table = provider_variation(ep, PROVIDERS)
    p = bundled_price(ep, table)
    assert p["cap_value"] == 5545.0
    assert p["bundled_price"] == 644.5
    assert p["bundled_price"] < ep["total_cost"].mean()
    assert p["n_capped"] == 1
    assert p["n_at_or_under_price"] == 9
    assert p["n_over_price"] == 1
    assert p["n_at_or_under_price"] + p["n_over_price"] == len(ep)
    assert p["flagged_providers"] == []


def test_flagged_provider_difference_and_total_excess():
    # 15 episodes at 1000 and 5 at 1201. Cap = 1201 (nothing is capped).
    # Price = (15 * 1000 + 5 * 1201) / 20 = 1050.25. Provider D is flagged.
    ep = flat([("A", 1000.0)] * 15 + [("D", 1201.0)] * 5)
    table = provider_variation(ep, PROVIDERS)
    p = bundled_price(ep, table)
    assert p["bundled_price"] == 1050.25
    assert p["n_capped"] == 0
    assert len(p["flagged_providers"]) == 1
    row = p["flagged_providers"][0]
    assert row["provider_id"] == "D"
    assert row["provider_name"] == "Delta"
    assert row["mean_capped_cost"] == 1201.0
    assert row["difference_vs_price"] == 150.75
    assert row["total_excess"] == 753.75


@pytest.mark.skipif(not (config.OUTPUT_DIR / "episodes.csv").exists(),
                    reason="pipeline output data/output/episodes.csv not built")
def test_real_episodes_give_sane_bundled_price():
    ep = pd.read_csv(config.OUTPUT_DIR / "episodes.csv")
    providers = pd.read_csv(config.RAW_DIR / "providers.csv")
    table = provider_variation(ep, providers)
    p = bundled_price(ep, table)
    assert not table.empty
    assert 0 < p["bundled_price"] <= ep["total_cost"].mean()
