# Episode Pricing Analytics

I built a small version of an episode pricing workflow: a pandas pipeline that checks claims quality, groups clean claims into total knee replacement episodes, and proposes a bundled price.

Live results page: https://episode-claims-analytics.netlify.app

## Key results

- **Claims:** 25,518 synthetic claims in, 24,380 kept. 1,138 (4.46%) were rejected.
- **Top reject reasons:** `conflicting_claim_id` (254, 22% of rejects), then `non_positive_amount` and `exact_duplicate_row` (127 each).
- **Episodes:** 298 total knee replacement episodes built. Median episode cost is $21,031.82.
- **Bundled price:** $22,620.87, the mean of costs capped at the 95th percentile ($33,461.19). That is $406.42 below the uncapped mean of $23,027.29. 15 episodes were capped.
- **Flagged providers (median above the overall median):** Lakeshore Orthopedic Hospital (55% above), Granite Peak Orthopedic Surgery Center (39% above), and Riverside Orthopedic Surgery Center (38% above).

## What it does

1. **Generate synthetic data.** Creates members, providers and claims, with errors planted on purpose so the checks can be tested.
2. **Check quality.** Runs nine ordered checks. Every rejected claim is written to `data/clean/claims_rejected.csv` with a reason.
3. **Build episodes and price.** Groups clean claims around each knee replacement trigger, summarises episode cost, compares providers, and proposes a capped-mean bundled price.

## How to run

```bash
pip install -r requirements.txt
python run_all.py      # generate data, check quality, build episodes, price, build the report
pytest                 # run the tests
```

Then open `site/index.html` (the same page as `data/output/report.html`) or the notebook at `notebooks/findings.ipynb`. The notebook reads the saved outputs and does not re-run the pipeline. To publish the page, drag the `site/` folder onto Netlify Drop.

## Episode definition

All values live in `src/config.py`.

| Rule | Setting |
|---|---|
| Trigger claim | CPT `27447` (total knee arthroplasty) |
| Window before trigger | 30 days |
| Window after trigger | 90 days |
| Overlap rule | A new trigger is dropped if it is fewer than 120 days after the last kept trigger for the same member |
| Outlier cap | 95th percentile of episode cost |
| Provider flag | Median more than 1.20 times the overall median |
| Minimum episodes per provider | 5 |

## Project structure

```
episode-pricing-analytics/
├── CLAUDE.md                    project rules for Claude Code
├── README.md
├── requirements.txt
├── run_all.py                   runs the whole pipeline
├── data/
│   ├── raw/                     generated inputs and planted_errors.csv
│   ├── clean/                   claims_clean.csv, claims_rejected.csv
│   └── output/                  quality and pricing outputs, episodes.csv, provider_variation.csv
├── notebooks/
│   └── findings.ipynb           executed walkthrough of the outputs
├── site/                        static results page (built by src/report.py)
├── src/
│   ├── config.py                all thresholds and episode rules
│   ├── generate_data.py
│   ├── quality_checks.py
│   ├── episodes.py
│   ├── pricing.py
│   └── report.py
└── tests/
    ├── conftest.py
    ├── test_quality_checks.py
    ├── test_episodes.py
    └── test_pricing.py
```

## Data quality checks

Checks run in this order. Each rejected row gets the reason of the first check it fails.

| # | Reject reason | Rule |
|---|---|---|
| 1 | `unparseable_value` | Dates must parse and `allowed_amount` must be numeric |
| 2 | `missing_key_field` | `member_id` and `cpt_code` must not be blank |
| 3 | `exact_duplicate_row` | Identical rows: first copy kept, later copies rejected |
| 4 | `conflicting_claim_id` | A `claim_id` on more than one differing row: all copies rejected |
| 5 | `non_positive_amount` | `allowed_amount` must be greater than zero |
| 6 | `paid_before_service` | `paid_date` must not be earlier than `service_date` |
| 7 | `future_service_date` | `service_date` must not be after the as-of date |
| 8 | `unknown_member_id` | `member_id` must exist in the members file |
| 9 | `outside_eligibility` | `service_date` must fall within the member's eligibility window |

## How I used Claude Code

- I split the work into small steps, guided by a short `CLAUDE.md` with the project rules (pandas only, no silent drops, all thresholds in config).
- I added tests for the episode window edges and the overlap rule, and for each reject reason.
- I checked the results against the planted errors. All 1,011 planted error claim IDs appear in the rejected file. The only copies that stay in the clean file are the first copy of each exact duplicate, by design.

## Limitations

- The data is synthetic. Errors are planted on purpose, so the reject rates say nothing about real claims.
- There is one episode type (total knee replacement) and one trigger code.
- Costs are not adjusted for patient risk, so providers that treat sicker patients may look more expensive.
- The bundled price is a simple capped mean, not a tested pricing model.
