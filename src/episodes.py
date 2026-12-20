"""Episode builder: group clean claims into total knee replacement episodes.

Run from the project root: python src/episodes.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

EPISODE_COLUMNS = [
    "episode_id", "member_id", "provider_id", "trigger_date", "claim_count",
    "pre_cost", "surgery_cost", "post_cost", "total_cost",
]
REQUIRED_COLUMNS = ["claim_id", "member_id", "provider_id", "service_date",
                    "cpt_code", "allowed_amount"]
DATE_FMT = "%Y-%m-%d"


def prepare_claims(claims: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with service_date as datetime and allowed_amount as float.

    Raises ValueError if required columns are missing or any date/amount fails to
    parse (clean claims should never have this; we fail loudly rather than drop rows).
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in claims.columns]
    if missing:
        raise ValueError(f"claims is missing required columns: {', '.join(missing)}")
    out = claims.copy()
    out["service_date"] = pd.to_datetime(out["service_date"], format=DATE_FMT, errors="coerce")
    out["allowed_amount"] = pd.to_numeric(out["allowed_amount"], errors="coerce")
    if out["service_date"].isna().any() or out["allowed_amount"].isna().any():
        raise ValueError("claims has unparseable service_date or allowed_amount values")
    return out


def find_triggers(claims: pd.DataFrame) -> pd.DataFrame:
    """Return trigger claims (cpt_code == TRIGGER_CPT) sorted by member, date, claim_id."""
    trig = claims[claims["cpt_code"].astype(str) == config.TRIGGER_CPT]
    return trig.sort_values(["member_id", "service_date", "claim_id"]).reset_index(drop=True)


def select_triggers(triggers: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Apply the overlap rule; return (kept triggers, number of dropped triggers).

    Per member, in date order, a trigger is kept only if it is at least
    MIN_DAYS_BETWEEN_TRIGGERS days after the previously KEPT trigger.
    Expects triggers sorted by member_id then service_date.
    """
    keep = []
    last_member, last_kept = None, None
    for member, date in zip(triggers["member_id"], triggers["service_date"]):
        if member != last_member:
            last_member, last_kept = member, None
        ok = last_kept is None or (date - last_kept).days >= config.MIN_DAYS_BETWEEN_TRIGGERS
        keep.append(ok)
        if ok:
            last_kept = date
    mask = pd.Series(keep, index=triggers.index, dtype=bool)
    return triggers[mask].reset_index(drop=True), int((~mask).sum())


def count_dropped_triggers(claims: pd.DataFrame) -> int:
    """Return how many trigger claims the overlap rule drops for these claims."""
    _, dropped = select_triggers(find_triggers(prepare_claims(claims)))
    return dropped


def window_bounds(trigger_date: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the inclusive (start, end) of the episode window for a trigger date."""
    return (trigger_date - pd.Timedelta(days=config.DAYS_BEFORE),
            trigger_date + pd.Timedelta(days=config.DAYS_AFTER))


def episode_row(trigger: pd.Series, window: pd.DataFrame) -> dict:
    """Summarise one episode: claim count and pre/surgery/post/total cost."""
    date = trigger["service_date"]
    amt = window["allowed_amount"]
    pre = amt[window["service_date"] < date].sum()
    surgery = amt[window["service_date"] == date].sum()
    post = amt[window["service_date"] > date].sum()
    return {
        "member_id": trigger["member_id"], "provider_id": trigger["provider_id"],
        "trigger_date": date, "claim_count": len(window),
        "pre_cost": round(pre, 2), "surgery_cost": round(surgery, 2),
        "post_cost": round(post, 2), "total_cost": round(pre + surgery + post, 2),
    }


def collect_episodes(claims: pd.DataFrame, kept: pd.DataFrame) -> list[dict]:
    """Build one row per kept trigger, assigning each claim to at most one episode.

    Kept triggers are processed per member in date order, and a claim already used by
    an earlier episode is excluded from later ones (the earlier episode wins).
    """
    by_member = {m: g for m, g in claims.groupby("member_id")}
    rows, used = [], set()
    for _, trig in kept.iterrows():
        start, end = window_bounds(trig["service_date"])
        g = by_member[trig["member_id"]]
        window = g[(g["service_date"] >= start) & (g["service_date"] <= end)
                   & ~g.index.isin(used)]
        used.update(window.index)
        rows.append(episode_row(trig, window))
    return rows


def build_episodes(claims: pd.DataFrame) -> pd.DataFrame:
    """Build one row per knee replacement episode from clean claims.

    Rules (all values from config): a trigger is a claim with cpt_code == TRIGGER_CPT;
    the episode provider is the provider on the trigger claim. The window runs from
    DAYS_BEFORE days before to DAYS_AFTER days after the trigger date, both inclusive,
    and includes every claim of the same member in that window, whichever provider
    billed it. Triggers closer than MIN_DAYS_BETWEEN_TRIGGERS days to the previously
    kept trigger of the same member are dropped (see count_dropped_triggers; the count
    is also stored in result.attrs["dropped_triggers"]). Each claim belongs to at most
    one episode: if windows of two kept triggers overlap, the earlier episode wins, so
    no claim is counted twice. Episode ids (E0001...) follow trigger_date then member_id.
    """
    kept, dropped = select_triggers(find_triggers(prepare_claims(claims)))
    if kept.empty:
        result = pd.DataFrame(columns=EPISODE_COLUMNS)
    else:
        rows = collect_episodes(prepare_claims(claims), kept)
        result = pd.DataFrame(rows).sort_values(["trigger_date", "member_id"])
        result.insert(0, "episode_id", [f"E{i:04d}" for i in range(1, len(result) + 1)])
        result = result[EPISODE_COLUMNS].reset_index(drop=True)
    result.attrs["dropped_triggers"] = dropped
    return result


def main() -> None:
    """Read clean claims, build episodes, write episodes.csv and print a summary."""
    claims = pd.read_csv(config.CLEAN_DIR / "claims_clean.csv", dtype=str, keep_default_na=False)
    episodes = build_episodes(claims)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = episodes.copy()
    out["trigger_date"] = pd.to_datetime(out["trigger_date"]).dt.strftime(DATE_FMT)
    out.to_csv(config.OUTPUT_DIR / "episodes.csv", index=False)
    print(f"episodes built: {len(episodes)}")
    print(f"dropped triggers (overlap rule): {episodes.attrs['dropped_triggers']}")
    if len(episodes):
        print(f"total_cost median={episodes['total_cost'].median():.2f} "
              f"mean={episodes['total_cost'].mean():.2f}")


if __name__ == "__main__":
    main()
