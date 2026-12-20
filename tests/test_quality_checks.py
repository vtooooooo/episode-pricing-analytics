"""Tests for quality_checks using tiny hand-made data plus one integration test."""

import pandas as pd
import pytest

import config
from quality_checks import REQUIRED_CLAIM_COLUMNS, read_csv_str, run_quality_checks

AS_OF = "2026-01-31"
COLS = REQUIRED_CLAIM_COLUMNS


def members() -> pd.DataFrame:
    """Four members with known eligibility windows."""
    return pd.DataFrame({
        "member_id": ["M1", "M2", "M3", "M4"],
        "birth_year": ["1950", "1960", "1970", "1980"],
        "gender": ["F", "M", "F", "M"],
        "eligibility_start": ["2024-01-01"] * 4,
        "eligibility_end": ["2025-12-31"] * 4,
    })


def claim(cid, member="M1", svc="2024-06-01", paid="2024-06-15", cpt="99213", amt="100.00"):
    """Build one claim row as a list in COLS order."""
    return [cid, member, "P01", svc, paid, cpt, "I10", "Professional", amt]


def frame(rows) -> pd.DataFrame:
    """Build a claims DataFrame of strings."""
    return pd.DataFrame(rows, columns=COLS, dtype=str)


def reasons(rejected) -> dict:
    """Map claim_id to reject_reason (first occurrence)."""
    return rejected.drop_duplicates("claim_id").set_index("claim_id")["reject_reason"].to_dict()


def sample_claims() -> pd.DataFrame:
    """A dozen claims: two good, one example per reject reason, plus duplicates."""
    return frame([
        claim("G1"),
        claim("G2", member="M2", cpt="01402"),
        claim("U1", amt="abc"),
        claim("K1", cpt=""),
        claim("D1"), claim("D1"),
        claim("X1"), claim("X1", amt="55.00"),
        claim("N1", amt="0"),
        claim("P1", svc="2024-06-10", paid="2024-06-01"),
        claim("F1", svc="2026-02-15", paid="2026-02-20", member="M3"),
        claim("M9", member="MX"),
        claim("E1", svc="2023-12-31", paid="2024-01-10"),
    ])


def test_each_reason_and_good_claims_clean():
    """Each reject reason lands correctly and good claims stay clean."""
    clean, rejected = run_quality_checks(sample_claims(), members(), AS_OF)
    r = reasons(rejected)
    assert r["U1"] == "unparseable_value"
    assert r["K1"] == "missing_key_field"
    assert r["D1"] == "exact_duplicate_row"
    assert r["X1"] == "conflicting_claim_id"
    assert r["N1"] == "non_positive_amount"
    assert r["P1"] == "paid_before_service"
    assert r["F1"] == "future_service_date"
    assert r["M9"] == "unknown_member_id"
    assert r["E1"] == "outside_eligibility"
    assert set(clean["claim_id"]) == {"G1", "G2", "D1"}


def test_counts_add_up():
    """rows_in equals clean plus rejected."""
    claims = sample_claims()
    clean, rejected = run_quality_checks(claims, members(), AS_OF)
    assert len(claims) == len(clean) + len(rejected)


def test_missing_required_column_raises():
    """A missing required column raises ValueError naming it."""
    with pytest.raises(ValueError, match="cpt_code"):
        run_quality_checks(sample_claims().drop(columns=["cpt_code"]), members(), AS_OF)


def test_leading_zero_cpt_survives():
    """CPT 01402 stays a string with its leading zero."""
    clean, _ = run_quality_checks(sample_claims(), members(), AS_OF)
    assert "01402" in set(clean["cpt_code"])


def test_conflicting_claim_id_rejects_both():
    """Both copies of a conflicting claim_id are rejected."""
    _, rejected = run_quality_checks(sample_claims(), members(), AS_OF)
    assert (rejected["claim_id"] == "X1").sum() == 2
    assert set(rejected.loc[rejected["claim_id"] == "X1", "reject_reason"]) == {"conflicting_claim_id"}


def test_exact_duplicate_keeps_one_copy():
    """Exactly one copy of an exact duplicate stays clean; the other is rejected."""
    clean, rejected = run_quality_checks(sample_claims(), members(), AS_OF)
    assert (clean["claim_id"] == "D1").sum() == 1
    assert (rejected["claim_id"] == "D1").sum() == 1


def test_boundary_dates():
    """Eligibility edges and as-of date are inclusive; one day outside is rejected."""
    claims = frame([
        claim("B1", svc="2024-01-01", paid="2024-01-05"),
        claim("B2", svc="2025-12-31", paid="2026-01-05"),
        claim("B3", svc="2023-12-31", paid="2024-01-05"),
        claim("B4", svc="2026-01-01", paid="2026-01-05"),
        claim("B5", svc="2026-01-31", paid="2026-01-31", member="M4"),
    ])
    mem = members()
    mem.loc[mem["member_id"] == "M4", "eligibility_end"] = "2026-12-31"
    clean, rejected = run_quality_checks(claims, mem, AS_OF)
    assert set(clean["claim_id"]) == {"B1", "B2", "B5"}
    assert reasons(rejected) == {"B3": "outside_eligibility", "B4": "outside_eligibility"}


def test_clean_formatting_and_order():
    """Clean keeps column and row order, ISO dates and 2-decimal amounts."""
    clean, _ = run_quality_checks(frame([claim("A", amt="5"), claim("B", amt="7.5")]), members(), AS_OF)
    assert list(clean.columns) == COLS
    assert list(clean["claim_id"]) == ["A", "B"]
    assert list(clean["allowed_amount"]) == ["5.00", "7.50"]


RAW = config.RAW_DIR / "claims.csv"


@pytest.mark.skipif(not RAW.exists(), reason="raw data not generated")
def test_integration_planted_errors_caught():
    """On real data, counts add up and planted single-row errors are never clean."""
    claims = read_csv_str(RAW)
    mem = read_csv_str(config.RAW_DIR / "members.csv")
    clean, rejected = run_quality_checks(claims, mem, config.AS_OF_DATE)
    assert len(claims) == len(clean) + len(rejected)
    planted = pd.read_csv(config.RAW_DIR / "planted_errors.csv", dtype=str)
    types = ["non_positive_amount", "paid_before_service", "future_service_date",
             "unknown_member_id", "service_outside_eligibility", "missing_key_field"]
    ids = set(planted.loc[planted["error_type"].isin(types), "claim_id"])
    assert ids
    assert not ids & set(clean["claim_id"])
