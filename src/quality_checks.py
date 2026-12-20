"""Claim quality checks: split raw claims into clean and rejected rows.

Checks run in a fixed order; each row gets the reason of the first check it fails.
Run from the project root: python src/quality_checks.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

REQUIRED_CLAIM_COLUMNS = [
    "claim_id", "member_id", "provider_id", "service_date", "paid_date",
    "cpt_code", "diagnosis_code", "claim_type", "allowed_amount",
]
REQUIRED_MEMBER_COLUMNS = ["member_id", "eligibility_start", "eligibility_end"]

# (reason, description) in the order the checks are applied.
CHECKS = [
    ("unparseable_value", "Dates must parse as dates and allowed_amount must be numeric."),
    ("missing_key_field", "member_id and cpt_code must not be missing or blank."),
    ("exact_duplicate_row", "Rows identical in every column: first copy kept, later copies rejected."),
    ("conflicting_claim_id", "A claim_id on more than one (differing) row: all copies rejected."),
    ("non_positive_amount", "allowed_amount must be greater than zero."),
    ("paid_before_service", "paid_date must not be earlier than service_date."),
    ("future_service_date", "service_date must not be after the as-of date."),
    ("unknown_member_id", "member_id must exist in the members file."),
    ("outside_eligibility", "service_date must fall within the member's eligibility window (inclusive)."),
]
DATE_FMT = "%Y-%m-%d"


def read_csv_str(path: Path) -> pd.DataFrame:
    """Read a CSV with every column as text so leading zeros survive; blanks stay ''."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def check_schema(df: pd.DataFrame, required: list[str], name: str) -> None:
    """Raise ValueError listing any required columns missing from df."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")


def is_blank(series: pd.Series) -> pd.Series:
    """True where a value is NaN or only whitespace."""
    return series.isna() | series.astype(str).str.strip().eq("")


def parse_dates(series: pd.Series) -> pd.Series:
    """Parse ISO dates; anything unparseable or blank becomes NaT."""
    text = series.where(~is_blank(series), None)
    return pd.to_datetime(text, format=DATE_FMT, errors="coerce")


def parse_amounts(series: pd.Series) -> pd.Series:
    """Parse amounts as numbers; anything non-numeric or blank becomes NaN."""
    return pd.to_numeric(series.where(~is_blank(series), None), errors="coerce")


def build_parsed(claims: pd.DataFrame) -> pd.DataFrame:
    """Return parsed service_date, paid_date and allowed_amount aligned to claims."""
    return pd.DataFrame({
        "service_date": parse_dates(claims["service_date"]),
        "paid_date": parse_dates(claims["paid_date"]),
        "allowed_amount": parse_amounts(claims["allowed_amount"]),
    }, index=claims.index)


def eligibility_flags(claims: pd.DataFrame, parsed: pd.DataFrame,
                      members: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return (unknown_member, outside_eligibility) boolean series for claims."""
    m = members.drop_duplicates("member_id").set_index("member_id")
    start = claims["member_id"].map(pd.to_datetime(m["eligibility_start"], format=DATE_FMT, errors="coerce"))
    end = claims["member_id"].map(pd.to_datetime(m["eligibility_end"], format=DATE_FMT, errors="coerce"))
    unknown = ~claims["member_id"].isin(m.index)
    outside = (parsed["service_date"] < start) | (parsed["service_date"] > end)
    return unknown, outside.fillna(False)


def failing_masks(claims: pd.DataFrame, members: pd.DataFrame, as_of: pd.Timestamp) -> dict:
    """Return a boolean mask per reason; masks are evaluated on all rows (order applied later).

    The duplicate masks are computed here on all rows, but run_quality_checks recomputes
    them on the still-unrejected subset so earlier rejections do not interfere.
    """
    parsed = build_parsed(claims)
    unknown, outside = eligibility_flags(claims, parsed, members)
    return {
        "unparseable_value": parsed.isna().any(axis=1),
        "missing_key_field": is_blank(claims["member_id"]) | is_blank(claims["cpt_code"]),
        "non_positive_amount": parsed["allowed_amount"] <= 0,
        "paid_before_service": parsed["paid_date"] < parsed["service_date"],
        "future_service_date": parsed["service_date"] > as_of,
        "unknown_member_id": unknown,
        "outside_eligibility": outside,
    }


def run_quality_checks(claims: pd.DataFrame, members: pd.DataFrame,
                       as_of_date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply all checks in order; return (clean, rejected). Rejected has a reject_reason column."""
    check_schema(claims, REQUIRED_CLAIM_COLUMNS, "claims")
    check_schema(members, REQUIRED_MEMBER_COLUMNS, "members")
    as_of = pd.Timestamp(as_of_date)
    cols = list(claims.columns)
    work = claims.reset_index(drop=True).copy()
    members = members.fillna("")
    masks = failing_masks(work, members, as_of)
    reason = pd.Series(pd.NA, index=work.index, dtype="object")

    def apply(name: str, mask: pd.Series) -> None:
        """Assign reason to rows that are still unrejected and fail this check."""
        reason[mask.fillna(False) & reason.isna()] = name

    apply("unparseable_value", masks["unparseable_value"])
    apply("missing_key_field", masks["missing_key_field"])
    live = reason.isna()
    apply("exact_duplicate_row", live & work.fillna("").duplicated(keep="first"))
    live = reason.isna()
    ids = work["claim_id"]
    apply("conflicting_claim_id", live & ids.where(live).duplicated(keep=False) & ids.notna())
    for name in ["non_positive_amount", "paid_before_service", "future_service_date",
                 "unknown_member_id", "outside_eligibility"]:
        apply(name, masks[name])

    parsed = build_parsed(work)
    out = work.copy()
    ok = reason.isna()
    out.loc[ok, "service_date"] = parsed.loc[ok, "service_date"].dt.strftime(DATE_FMT)
    out.loc[ok, "paid_date"] = parsed.loc[ok, "paid_date"].dt.strftime(DATE_FMT)
    out.loc[ok, "allowed_amount"] = parsed.loc[ok, "allowed_amount"].map("{:.2f}".format)
    clean = out.loc[ok, cols].reset_index(drop=True)
    rejected = work.loc[~ok, cols].copy()
    rejected["reject_reason"] = reason[~ok]
    return clean, rejected.reset_index(drop=True)


def build_summary(rows_in: int, clean: pd.DataFrame, rejected: pd.DataFrame,
                  as_of_date: str) -> dict:
    """Build the summary dict written to quality_summary.json."""
    counts = rejected["reject_reason"].value_counts()
    return {
        "as_of_date": as_of_date,
        "rows_in": rows_in,
        "rows_clean": len(clean),
        "rows_rejected": len(rejected),
        "pct_kept": round(100 * len(clean) / rows_in, 2) if rows_in else 0.0,
        "reject_counts": {r: int(counts.get(r, 0)) for r, _ in CHECKS},
        "checks": [{"reason": r, "description": d} for r, d in CHECKS],
    }


def build_report(summary: dict) -> str:
    """Render the summary as a plain markdown report."""
    n = summary["rows_in"]
    lines = [
        "# Claims Data Quality Report", "",
        f"As of: {summary['as_of_date']}", "",
        "## Summary", "",
        "| Measure | Value |", "|---|---|",
        f"| Rows in | {n} |",
        f"| Rows clean | {summary['rows_clean']} |",
        f"| Rows rejected | {summary['rows_rejected']} |",
        f"| % kept | {summary['pct_kept']:.2f}% |", "",
        "## Rejects by reason", "",
        "| Reason | Count | % of rows in |", "|---|---|---|",
    ]
    for reason, count in summary["reject_counts"].items():
        pct = 100 * count / n if n else 0.0
        lines.append(f"| {reason} | {count} | {pct:.2f}% |")
    lines += ["", "## Checks (in order applied)", ""]
    lines += [f"{i}. {c['reason']}: {c['description']}" for i, c in enumerate(summary["checks"], 1)]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Read raw files, run checks, write clean/rejected CSVs, report and summary."""
    claims = read_csv_str(config.RAW_DIR / "claims.csv")
    members = read_csv_str(config.RAW_DIR / "members.csv")
    clean, rejected = run_quality_checks(claims, members, config.AS_OF_DATE)
    assert len(claims) == len(clean) + len(rejected), "row count invariant violated"
    for d in (config.CLEAN_DIR, config.OUTPUT_DIR):
        d.mkdir(parents=True, exist_ok=True)
    clean.to_csv(config.CLEAN_DIR / "claims_clean.csv", index=False)
    rejected.to_csv(config.CLEAN_DIR / "claims_rejected.csv", index=False)
    summary = build_summary(len(claims), clean, rejected, config.AS_OF_DATE)
    (config.OUTPUT_DIR / "quality_summary.json").write_text(json.dumps(summary, indent=2))
    (config.OUTPUT_DIR / "quality_report.md").write_text(build_report(summary))
    print(f"rows_in={summary['rows_in']} clean={summary['rows_clean']} "
          f"rejected={summary['rows_rejected']} kept={summary['pct_kept']}%")
    for reason, count in summary["reject_counts"].items():
        print(f"  {reason}: {count}")


if __name__ == "__main__":
    main()
