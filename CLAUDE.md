# CLAUDE.md

## Project
A small version of an episode-of-care pricing workflow: a pandas pipeline that checks
synthetic claims for quality problems, groups clean claims into total knee replacement
episodes, and proposes a bundled price. Results are published as one static page.

## Rules
- Use pandas, numpy and matplotlib only. Keep functions small, with docstrings and type hints.
- Never drop rows silently: every removed claim goes to `claims_rejected.csv` with a reason.
- All thresholds and episode rules live in `src/config.py`, never hard-coded.
- Every number on the results page comes from the pipeline outputs, never typed by hand.
- Synthetic data only. Never add real patient data.
- Run `pytest` after each change; commit after each step with a clear message.

## Commands
- `python run_all.py`: generate data, run checks, build episodes, price, build the report
- `pytest`: run the tests
