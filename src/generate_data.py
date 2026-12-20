"""Generate FAKE episode-of-care claims data with planted data quality errors.

Writes members.csv, providers.csv, claims.csv and planted_errors.csv to RAW_DIR.
Deterministic: a single numpy default_rng(RANDOM_SEED) drives every random draw.

Run from the project root:  python src/generate_data.py
"""

import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from config import (
    AS_OF_DATE,
    DATA_END,
    DATA_START,
    DAYS_AFTER,
    DAYS_BEFORE,
    ERROR_RATE,
    EPISODE_NAME,
    N_KNEE_MEMBERS,
    N_MEMBERS,
    N_PROVIDERS,
    N_ROUTINE_CLAIMS,
    RANDOM_SEED,
    RAW_DIR,
    TRIGGER_CPT,
)

# Generator-only settings that are not in config.py
ELIG_START = date(2023, 12, 1)
ELIG_END = date(2026, 12, 31)
BIRTH_YEAR_RANGE = (1945, 1975)          # inclusive
EARLY_END_SHARE = 0.05                   # members whose eligibility ends mid-period
EARLY_END_RANGE = (date(2024, 6, 1), date(2025, 6, 30))
SURGERY_RANGE = (date(2024, 3, 1), date(2025, 8, 31))
N_EXPENSIVE_PROVIDERS = 3
NORMAL_MULT_RANGE = (0.9, 1.1)
EXPENSIVE_MULT_RANGE = (1.4, 1.6)
EPISODE_NOISE_SD = 0.08
COMPLICATION_RATE = 0.04
PREOP_MIN_DAYS = 3
PT_DAYS = (7, 85)
FOLLOWUP_DAYS = (10, 60)
READMIT_DAYS = (5, 40)
PAID_LAG_DAYS = (10, 45)                 # inclusive

ANESTHESIA_CPT = "01402"
ROUTINE_CPTS = ["99213", "99214", "80053", "85025", "71046", "93000"]
ROUTINE_DX = ["Z00.00", "I10", "E11.9", "M54.5", "J06.9"]
ROUTINE_AMOUNT_RANGE = (60.0, 400.0)
CLAIM_COLUMNS = [
    "claim_id", "member_id", "provider_id", "service_date", "paid_date",
    "cpt_code", "diagnosis_code", "claim_type", "allowed_amount",
]
PROVIDER_NAME_STEMS = [
    "Riverside", "Lakeshore", "Summit", "Harbor", "Maple Grove", "Cedar Ridge",
    "Pinecrest", "Granite Peak", "Bayview", "Oakridge", "Northgate", "Westfield",
    "Stonebridge", "Ironwood", "Silver Creek",
]
ERROR_TYPES = [
    "duplicate_claim_id",
    "exact_duplicate_row",
    "non_positive_amount",
    "missing_key_field",
    "paid_before_service",
    "future_service_date",
    "unknown_member_id",
    "service_outside_eligibility",
]
UNKNOWN_MEMBER_ID = "M99999"


def episode_amount(rng, base, mult):
    return round(base * mult * rng.normal(1.0, EPISODE_NOISE_SD), 2)


def episode_dx(rng):
    return "M17.12" if rng.random() < 0.10 else "M17.11"


def main():
    rng = np.random.default_rng(RANDOM_SEED)
    data_start = date.fromisoformat(DATA_START)
    data_end = date.fromisoformat(DATA_END)
    as_of = date.fromisoformat(AS_OF_DATE)

    def make_claim(member_id, provider_id, service, cpt, dx, claim_type, amount):
        paid = service + timedelta(days=int(rng.integers(PAID_LAG_DAYS[0], PAID_LAG_DAYS[1] + 1)))
        return {
            "claim_id": None,
            "member_id": member_id,
            "provider_id": provider_id,
            "service_date": service,
            "paid_date": paid,
            "cpt_code": cpt,
            "diagnosis_code": dx,
            "claim_type": claim_type,
            "allowed_amount": round(float(amount), 2),
        }

    # ---- Members ---------------------------------------------------------
    member_ids = [f"M{i + 1:05d}" for i in range(N_MEMBERS)]
    birth_years = rng.integers(BIRTH_YEAR_RANGE[0], BIRTH_YEAR_RANGE[1] + 1, size=N_MEMBERS)
    genders = rng.choice(["F", "M"], size=N_MEMBERS)
    early_flag = np.zeros(N_MEMBERS, dtype=bool)
    early_flag[rng.choice(N_MEMBERS, size=round(EARLY_END_SHARE * N_MEMBERS), replace=False)] = True
    early_end_ords = rng.integers(
        EARLY_END_RANGE[0].toordinal(), EARLY_END_RANGE[1].toordinal() + 1, size=N_MEMBERS
    )
    elig_start = [ELIG_START] * N_MEMBERS
    elig_end = [
        date.fromordinal(int(early_end_ords[i])) if early_flag[i] else ELIG_END
        for i in range(N_MEMBERS)
    ]
    members = pd.DataFrame({
        "member_id": member_ids,
        "birth_year": birth_years,
        "gender": genders,
        "eligibility_start": [d.isoformat() for d in elig_start],
        "eligibility_end": [d.isoformat() for d in elig_end],
    })
    elig_end_by_id = {mid: elig_end[i] for i, mid in enumerate(member_ids)}

    # ---- Providers -------------------------------------------------------
    if N_PROVIDERS > len(PROVIDER_NAME_STEMS):
        raise ValueError("Add more PROVIDER_NAME_STEMS for N_PROVIDERS")
    if N_EXPENSIVE_PROVIDERS > N_PROVIDERS:
        raise ValueError("N_EXPENSIVE_PROVIDERS cannot exceed N_PROVIDERS")
    provider_ids = [f"P{i + 1:02d}" for i in range(N_PROVIDERS)]
    facility_types = rng.choice(["Hospital", "Surgery Center"], size=N_PROVIDERS, p=[0.6, 0.4])
    states = rng.choice(["CT", "NY", "NJ", "MA"], size=N_PROVIDERS)
    provider_names = [
        f"{PROVIDER_NAME_STEMS[i]} "
        f"{'Orthopedic Hospital' if facility_types[i] == 'Hospital' else 'Orthopedic Surgery Center'}"
        for i in range(N_PROVIDERS)
    ]
    providers = pd.DataFrame({
        "provider_id": provider_ids,
        "provider_name": provider_names,
        "facility_type": facility_types,
        "state": states,
    })
    # Hidden cost multiplier: used only inside this script, never written out.
    cost_mult = rng.uniform(NORMAL_MULT_RANGE[0], NORMAL_MULT_RANGE[1], size=N_PROVIDERS)
    expensive = rng.choice(N_PROVIDERS, size=N_EXPENSIVE_PROVIDERS, replace=False)
    cost_mult[expensive] = rng.uniform(
        EXPENSIVE_MULT_RANGE[0], EXPENSIVE_MULT_RANGE[1], size=N_EXPENSIVE_PROVIDERS
    )

    rows = []

    # ---- Routine claims --------------------------------------------------
    for _ in range(N_ROUTINE_CLAIMS):
        m = int(rng.integers(N_MEMBERS))
        p = int(rng.integers(N_PROVIDERS))
        lo = max(data_start, elig_start[m]).toordinal()
        hi = min(data_end, elig_end[m]).toordinal()
        service = date.fromordinal(int(rng.integers(lo, hi + 1)))
        cpt = ROUTINE_CPTS[int(rng.integers(len(ROUTINE_CPTS)))]
        dx = ROUTINE_DX[int(rng.integers(len(ROUTINE_DX)))]
        amount = rng.uniform(ROUTINE_AMOUNT_RANGE[0], ROUTINE_AMOUNT_RANGE[1])
        rows.append(make_claim(member_ids[m], provider_ids[p], service, cpt, dx, "Professional", amount))

    # ---- Knee replacement episodes --------------------------------------
    non_early = np.flatnonzero(~early_flag)
    knee_members = rng.choice(non_early, size=N_KNEE_MEMBERS, replace=False)
    # Spread episodes evenly over providers so the expensive ones get a fair share.
    knee_providers = np.resize(np.arange(N_PROVIDERS), N_KNEE_MEMBERS)
    rng.shuffle(knee_providers)
    surg_lo = SURGERY_RANGE[0].toordinal()
    surg_hi = SURGERY_RANGE[1].toordinal()
    n_complications = 0

    for m, p in zip(knee_members, knee_providers):
        m, p = int(m), int(p)
        mid, pid = member_ids[m], provider_ids[p]
        mult = float(cost_mult[p])
        surgery = date.fromordinal(int(rng.integers(surg_lo, surg_hi + 1)))
        if not (elig_start[m] <= surgery - timedelta(days=DAYS_BEFORE)
                and elig_end[m] >= surgery + timedelta(days=DAYS_AFTER)):
            raise RuntimeError(f"Knee member {mid} not eligible across the episode window")

        rows.append(make_claim(mid, pid, surgery, TRIGGER_CPT, episode_dx(rng), "Facility",
                               episode_amount(rng, 16000, mult)))
        rows.append(make_claim(mid, pid, surgery, ANESTHESIA_CPT, episode_dx(rng), "Professional",
                               episode_amount(rng, 1800, mult)))

        for _ in range(int(rng.integers(1, 4))):
            before = int(rng.integers(PREOP_MIN_DAYS, DAYS_BEFORE + 1))
            if rng.random() < 0.5:
                cpt, base = "99213", 150
            else:
                cpt, base = "73562", 220
            rows.append(make_claim(mid, pid, surgery - timedelta(days=before), cpt, episode_dx(rng),
                                   "Professional", episode_amount(rng, base, mult)))

        for _ in range(int(rng.integers(8, 15))):
            after = int(rng.integers(PT_DAYS[0], PT_DAYS[1] + 1))
            rows.append(make_claim(mid, pid, surgery + timedelta(days=after), "97110", episode_dx(rng),
                                   "Professional", episode_amount(rng, 140, mult)))

        for _ in range(int(rng.integers(2, 4))):
            after = int(rng.integers(FOLLOWUP_DAYS[0], FOLLOWUP_DAYS[1] + 1))
            rows.append(make_claim(mid, pid, surgery + timedelta(days=after), "99213", episode_dx(rng),
                                   "Professional", episode_amount(rng, 150, mult)))

        if rng.random() < COMPLICATION_RATE:
            n_complications += 1
            after = int(rng.integers(READMIT_DAYS[0], READMIT_DAYS[1] + 1))
            base = rng.uniform(9000, 15000)
            rows.append(make_claim(mid, pid, surgery + timedelta(days=after), "99223", episode_dx(rng),
                                   "Facility", episode_amount(rng, base, mult)))

    # Clean claim IDs, assigned in build order.
    for i, r in enumerate(rows):
        r["claim_id"] = f"C{i + 1:07d}"

    n_clean = len(rows)
    clean_surgery_rows = sum(1 for r in rows if r["cpt_code"] == TRIGGER_CPT)

    # ---- Planted errors --------------------------------------------------
    total_errors = round(ERROR_RATE * n_clean)
    base_count, extra = divmod(total_errors, len(ERROR_TYPES))
    counts = {t: base_count + (1 if k < extra else 0) for k, t in enumerate(ERROR_TYPES)}

    used = np.zeros(n_clean, dtype=bool)
    early_ids = {member_ids[i] for i in np.flatnonzero(early_flag)}
    is_early_row = np.array([r["member_id"] in early_ids for r in rows], dtype=bool)

    def take(pool_mask, k):
        pool = np.flatnonzero(pool_mask & ~used)
        if len(pool) < k:
            raise RuntimeError(f"Not enough candidate rows: need {k}, have {len(pool)}")
        chosen = rng.choice(pool, size=k, replace=False)
        used[chosen] = True
        return [int(c) for c in chosen]

    planted = []      # (claim_id, error_type)
    appended = []     # extra rows appended to the file

    # Eligibility error first: it needs members with early-ending eligibility.
    all_true = np.ones(n_clean, dtype=bool)
    for i in take(is_early_row, counts["service_outside_eligibility"]):
        r = rows[i]
        e = elig_end_by_id[r["member_id"]]
        r["service_date"] = e + timedelta(days=int(rng.integers(1, 61)))
        r["paid_date"] = r["service_date"] + timedelta(days=int(rng.integers(PAID_LAG_DAYS[0], PAID_LAG_DAYS[1] + 1)))
        planted.append((r["claim_id"], "service_outside_eligibility"))

    for i in take(all_true, counts["duplicate_claim_id"]):
        src = rows[i]
        dup = dict(src)
        dup["allowed_amount"] = round(src["allowed_amount"] + rng.uniform(25.0, 300.0), 2)
        appended.append(dup)
        planted.append((src["claim_id"], "duplicate_claim_id"))

    for i in take(all_true, counts["exact_duplicate_row"]):
        src = rows[i]
        appended.append(dict(src))
        planted.append((src["claim_id"], "exact_duplicate_row"))

    for i in take(all_true, counts["non_positive_amount"]):
        r = rows[i]
        r["allowed_amount"] = 0.0 if rng.random() < 0.5 else -round(float(rng.uniform(5, 500)), 2)
        planted.append((r["claim_id"], "non_positive_amount"))

    n_missing = counts["missing_key_field"]
    n_missing_member = n_missing // 2
    for k, i in enumerate(take(all_true, n_missing)):
        r = rows[i]
        if k < n_missing_member:
            r["member_id"] = ""
        else:
            r["cpt_code"] = ""
        planted.append((r["claim_id"], "missing_key_field"))

    for i in take(all_true, counts["paid_before_service"]):
        r = rows[i]
        r["paid_date"] = r["service_date"] - timedelta(days=int(rng.integers(1, 31)))
        planted.append((r["claim_id"], "paid_before_service"))

    for i in take(all_true, counts["future_service_date"]):
        r = rows[i]
        r["service_date"] = as_of + timedelta(days=int(rng.integers(1, 61)))
        r["paid_date"] = r["service_date"] + timedelta(days=int(rng.integers(PAID_LAG_DAYS[0], PAID_LAG_DAYS[1] + 1)))
        planted.append((r["claim_id"], "future_service_date"))

    for i in take(all_true, counts["unknown_member_id"]):
        r = rows[i]
        r["member_id"] = UNKNOWN_MEMBER_ID
        planted.append((r["claim_id"], "unknown_member_id"))

    # ---- Assemble, shuffle, write ----------------------------------------
    final = rows + appended
    order = rng.permutation(len(final))
    final = [final[j] for j in order]

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    members.to_csv(RAW_DIR / "members.csv", index=False)
    providers.to_csv(RAW_DIR / "providers.csv", index=False)

    claims_df = pd.DataFrame(final, columns=CLAIM_COLUMNS)
    for col in ["service_date", "paid_date"]:
        claims_df[col] = claims_df[col].map(lambda d: d.isoformat())
    claims_df.to_csv(RAW_DIR / "claims.csv", index=False, float_format="%.2f")

    errors_df = pd.DataFrame(planted, columns=["claim_id", "error_type"])
    errors_df.to_csv(RAW_DIR / "planted_errors.csv", index=False)

    # ---- Summary ---------------------------------------------------------
    print(f"Episode: {EPISODE_NAME} (CPT {TRIGGER_CPT})")
    print(f"Output folder: {RAW_DIR}")
    print(f"members.csv rows:        {len(members)}")
    print(f"providers.csv rows:      {len(providers)}")
    print(f"claims.csv rows:         {len(claims_df)}")
    print(f"  clean {TRIGGER_CPT} rows before corruption: {clean_surgery_rows}")
    print(f"Knee episodes:           {N_KNEE_MEMBERS}")
    print(f"Complication episodes:   {n_complications}")
    print("Planted errors per type:")
    for t in ERROR_TYPES:
        print(f"  {t:<28} {sum(1 for _, et in planted if et == t)}")
    print(f"  {'total':<28} {len(planted)}")


if __name__ == "__main__":
    main()
