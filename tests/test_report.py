"""Tests for src/report.py: build the results page from the pipeline outputs.

Skipped when the pipeline outputs are missing (run run_all.py first).
"""

import re

import pytest

import config
import report

REQUIRED_OUTPUTS = ["quality_summary.json", "pricing_summary.json",
                    "provider_variation.csv", "episodes.csv"]
pytestmark = pytest.mark.skipif(
    not all((config.OUTPUT_DIR / name).exists() for name in REQUIRED_OUTPUTS),
    reason="pipeline outputs missing; run run_all.py first",
)
URL_PATTERN = re.compile(r"https?://[^\s\"'<>]+")
DATA_URI_PATTERN = re.compile(r"data:image/png;base64,[A-Za-z0-9+/=]+")


@pytest.fixture(scope="module")
def built() -> dict:
    """Build every output once and return the paths and the page text."""
    paths = report.build_all()
    page = paths["report"].read_text(encoding="utf-8")
    return {"paths": paths, "html": page, "text": DATA_URI_PATTERN.sub("", page)}


def test_bundled_price_appears_formatted(built):
    price = report.load_outputs()["pricing"]["bundled_price"]["bundled_price"]
    assert f"${price:,.0f}" in built["html"]


def test_no_nan_or_none_in_text(built):
    assert "None" not in built["text"]
    assert re.search(r"\bnan\b", built["text"]) is None


def test_no_urls_unless_links_are_set(built):
    allowed = [u for u in (config.GITHUB_URL, config.LINKEDIN_URL) if u]
    for url in URL_PATTERN.findall(built["text"]):
        assert any(url.startswith(a) for a in allowed), url


def test_site_copy_matches_report(built):
    site = config.SITE_DIR / "index.html"
    assert site.exists()
    assert site.read_bytes() == built["paths"]["report"].read_bytes()


def test_charts_exist_and_are_not_empty(built):
    for name in ["cost_histogram", "provider_median", "cost_breakdown"]:
        path = config.OUTPUT_DIR / "charts" / f"{name}.png"
        assert path.exists() and path.stat().st_size > 0, name
