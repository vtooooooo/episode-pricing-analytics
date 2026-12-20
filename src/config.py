"""Project settings. Every threshold and rule lives here, never hard-coded elsewhere."""

from pathlib import Path

# --- Paths ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
OUTPUT_DIR = ROOT / "data" / "output"
SITE_DIR = ROOT / "site"

# --- Data generation -----------------------------------------------------
RANDOM_SEED = 42
N_MEMBERS = 2000
N_PROVIDERS = 15
N_KNEE_MEMBERS = 300          # members who get a knee replacement
N_ROUTINE_CLAIMS = 20000      # unrelated routine claims across all members
ERROR_RATE = 0.04             # share of claims that get a planted error
DATA_START = "2024-01-01"
DATA_END = "2025-12-31"
AS_OF_DATE = "2026-01-31"     # "today" for the future-date check

# --- Episode definition --------------------------------------------------
TRIGGER_CPT = "27447"         # total knee arthroplasty
EPISODE_NAME = "Total knee replacement"
DAYS_BEFORE = 30
DAYS_AFTER = 90
MIN_DAYS_BETWEEN_TRIGGERS = 120

# --- Pricing -------------------------------------------------------------
OUTLIER_CAP_PERCENTILE = 95
PROVIDER_FLAG_RATIO = 1.20    # flag providers 20% above the overall median
MIN_EPISODES_PER_PROVIDER = 5

# --- Results page --------------------------------------------------------
AUTHOR_NAME = "Vittu Ramadasu Darshan"
GITHUB_URL = "https://github.com/vtooooooo/episode-pricing-analytics.git"               # left empty: the page omits the link
LINKEDIN_URL = "https://www.linkedin.com/in/vitturamadasudarshan"             # left empty: the page omits the link
PAGE_TITLE = "Episode pricing: total knee replacement"
