"""Tests for src/episodes.py using tiny hand-made claims."""

import pandas as pd
import pytest

import config
from episodes import EPISODE_COLUMNS, build_episodes, count_dropped_triggers

T = pd.Timestamp("2025-01-01")


def claim(cid, member="M1", day=0, cpt="99213", amount=100.0, provider="P1", base=T):
    """Make one claim row dated base + day days."""
    return {"claim_id": cid, "member_id": member, "provider_id": provider,
            "service_date": (base + pd.Timedelta(days=day)).strftime("%Y-%m-%d"),
            "cpt_code": cpt, "allowed_amount": amount}


def trig(cid, member="M1", day=0, provider="P1", amount=1000.0, base=T):
    """Make a trigger claim."""
    return claim(cid, member, day, config.TRIGGER_CPT, amount, provider, base)


def frame(rows):
    """Build a claims DataFrame from row dicts."""
    return pd.DataFrame(rows)


def test_window_edges():
    rows = [trig("T"), claim("a", day=-30), claim("b", day=90),
            claim("c", day=-31), claim("d", day=91)]
    ep = build_episodes(frame(rows))
    assert len(ep) == 1
    assert ep.loc[0, "claim_count"] == 3  # trigger + day -30 + day +90


def test_split_sums_and_count():
    rows = [trig("T", amount=1000), claim("a", day=-5, amount=10.10),
            claim("b", day=-1, amount=20.20), claim("c", day=3, amount=5.05),
            claim("d", day=0, amount=50)]
    r = build_episodes(frame(rows)).iloc[0]
    assert r["pre_cost"] == 30.30
    assert r["surgery_cost"] == 1050
    assert r["post_cost"] == 5.05
    assert r["total_cost"] == round(r["pre_cost"] + r["surgery_cost"] + r["post_cost"], 2)
    assert r["claim_count"] == 5


def test_other_members_excluded_and_no_trigger_no_episode():
    rows = [trig("T"), claim("x", member="M2", day=1), claim("y", member="M2", day=-2)]
    ep = build_episodes(frame(rows))
    assert list(ep["member_id"]) == ["M1"]
    assert ep.loc[0, "claim_count"] == 1


def test_overlap_119_dropped_120_kept():
    rows = [trig("T1"), trig("T2", day=119)]
    ep = build_episodes(frame(rows))
    assert len(ep) == 1 and count_dropped_triggers(frame(rows)) == 1
    assert ep.attrs["dropped_triggers"] == 1
    rows = [trig("T1"), trig("T2", day=120)]
    assert len(build_episodes(frame(rows))) == 2
    assert count_dropped_triggers(frame(rows)) == 0


def test_dropped_compared_with_last_kept():
    rows = [trig("T1"), trig("T2", day=119), trig("T3", day=121)]
    assert len(build_episodes(frame(rows))) == 2  # T3 is 121 after kept T1
    assert count_dropped_triggers(frame(rows)) == 1


def test_claim_not_in_two_episodes():
    rows = [trig("T1"), trig("T2", day=120), claim("shared", day=90)]
    ep = build_episodes(frame(rows))
    assert ep["claim_count"].tolist() == [2, 1]
    assert ep["claim_count"].sum() == 3  # 3 distinct claims, none twice


def test_provider_from_trigger_claim():
    rows = [trig("T", provider="P9"), claim("a", day=1, provider="P2"),
            claim("b", day=-1, provider="P3")]
    assert build_episodes(frame(rows)).loc[0, "provider_id"] == "P9"


def test_empty_input():
    empty = frame([claim("a")]).iloc[0:0]
    ep = build_episodes(empty)
    assert ep.empty and list(ep.columns) == EPISODE_COLUMNS
    ep = build_episodes(frame([claim("a")]))
    assert ep.empty and list(ep.columns) == EPISODE_COLUMNS


def test_episode_id_format_and_order():
    rows = [trig("T1", member="M2", day=10), trig("T2", member="M1", day=10),
            trig("T3", member="M3", day=0)]
    ep = build_episodes(frame(rows))
    assert ep["episode_id"].tolist() == ["E0001", "E0002", "E0003"]
    assert ep["member_id"].tolist() == ["M3", "M1", "M2"]
    assert list(ep.columns) == EPISODE_COLUMNS


def test_integration_real_claims():
    path = config.CLEAN_DIR / "claims_clean.csv"
    if not path.exists():
        pytest.skip("clean claims not found")
    claims = pd.read_csv(path, dtype=str, keep_default_na=False)
    ep = build_episodes(claims)
    n_trig = int((claims["cpt_code"] == config.TRIGGER_CPT).sum())
    assert len(ep) + count_dropped_triggers(claims) == n_trig
    assert (ep["total_cost"] > 0).all()
    days = pd.to_datetime(claims["service_date"])
    in_any = set()
    for _, e in ep.iterrows():
        lo = e["trigger_date"] - pd.Timedelta(days=config.DAYS_BEFORE)
        hi = e["trigger_date"] + pd.Timedelta(days=config.DAYS_AFTER)
        m = (claims["member_id"] == e["member_id"]) & (days >= lo) & (days <= hi)
        in_any.update(claims.loc[m, "claim_id"])
    assert ep["claim_count"].sum() == len(in_any)
