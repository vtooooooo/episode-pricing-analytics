"""Run the full pipeline from the project root: python run_all.py

Steps run in the order listed in STEPS. To add a step (for example a report builder),
append a (name, script path) pair to STEPS.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402

STEPS = [
    ("generate data", "src/generate_data.py"),
    ("quality checks", "src/quality_checks.py"),
    ("build episodes", "src/episodes.py"),
    ("pricing", "src/pricing.py"),
    ("results page", "src/report.py"),
]


def run_steps(steps: list[tuple[str, str]]) -> None:
    """Run each script in order from the project root; raises CalledProcessError on failure."""
    for name, script in steps:
        print(f"=== {name} ===")
        subprocess.run([sys.executable, str(ROOT / script)], check=True, cwd=ROOT)


def print_key_numbers() -> None:
    """Print headline numbers from the pipeline's JSON summaries."""
    pricing = json.loads((config.OUTPUT_DIR / "pricing_summary.json").read_text())
    quality = json.loads((config.OUTPUT_DIR / "quality_summary.json").read_text())
    cost = pricing["cost_summary"]
    print("=== KEY NUMBERS ===")
    print(f"claims processed: {quality['rows_in']}")
    print(f"% kept: {quality['pct_kept']:.2f}%")
    print(f"episodes built: {cost['count']}")
    print(f"median episode cost: {cost['median']:.2f}")
    print(f"bundled price: {pricing['bundled_price']['bundled_price']:.2f}")


def main() -> int:
    """Run every step, then print key numbers. Returns the exit code."""
    try:
        run_steps(STEPS)
    except subprocess.CalledProcessError as exc:
        print(f"step failed (exit {exc.returncode}): {exc.cmd}", file=sys.stderr)
        return exc.returncode or 1
    print_key_numbers()
    return 0


if __name__ == "__main__":
    sys.exit(main())
