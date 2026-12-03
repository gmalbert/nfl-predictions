"""Exercise the primary workflows of a locally served production build."""

import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def ready(page):
    expect(page.locator("main")).to_have_attribute("aria-busy", "false", timeout=60_000)
    expect(page.get_by_text("Loading NFL data…", exact=True)).to_have_count(0, timeout=60_000)
    expect(page.get_by_text("Loading historical play-by-play…", exact=True)).to_have_count(0, timeout=60_000)
    errors = page.get_by_role("alert").all_text_contents()
    assert not any("Could not render" in error or "Could not load /static" in error for error in errors), errors


def download(page, label):
    with page.expect_download() as event:
        page.get_by_role("button", name=label, exact=True).click()
    return Path(event.value.path()).read_bytes()


def smoke(page, url, full_history):
    page.goto(url)
    ready(page)
    expect(page.get_by_role("heading", name="NFL Game Outcome Predictor")).to_be_visible()
    expect(page.get_by_role("tablist").first.get_by_role("tab")).to_have_count(8)
    for tab in page.get_by_role("tablist").first.get_by_role("tab").all():
        tab.click()
        expect(page.get_by_role("tabpanel").first).to_be_visible()
    page.get_by_role("button", name="Open sidebar").click()
    nav = page.get_by_role("navigation", name="Pages")
    assert b"game_id" in download(page, "Download Predictions").splitlines()[0]
    page.get_by_role("button", name="Generate Predictions PDF", exact=False).click()
    ready(page)
    assert download(page, "Download Predictions (PDF)").startswith(b"%PDF")
    page.get_by_role("button", name="Rebuild RSS", exact=False).click()
    ready(page)
    rss = download(page, "Download RSS Feed")
    assert b"<rss" in rss and url.encode() in rss

    nav.get_by_role("link", name="Historical Data").click()
    ready(page)
    expect(page.get_by_role("heading", name="Historical Data & Filters", exact=False)).to_be_visible()
    load_full = page.get_by_role("button", name="Load full historical play-by-play data")
    if full_history:
        load_full.click()
        ready(page)
        expect(load_full).to_have_count(0)
    page.get_by_label("Red Zone", exact=True).check()
    ready(page)
    assert b"yardline_100" in download(page, "📥 Export Filtered Data").splitlines()[0]
    page.get_by_role("button", name="Reset Presets").click()
    ready(page)
    expect(page.get_by_label("Red Zone", exact=True)).not_to_be_checked()

    nav.get_by_role("link", name="Player Props").click()
    ready(page)
    expect(page.get_by_role("heading", name="Player Props Predictions", exact=False)).to_be_visible()
    page.get_by_role("tab", name="DK Pick 6 Calculator", exact=False).click()
    page.get_by_label("Search Player", exact=False).fill("Josh Allen")
    expect(page.get_by_label("Stat Category")).to_be_visible(timeout=30_000)
    page.get_by_role("combobox", name="Select Player", exact=True).select_option(label="Josh Allen - QB")
    ready(page)
    line = page.get_by_role("spinbutton", name="DraftKings Pick 6 Line for Passing Yards", exact=True)
    line.fill("225.5")
    line.press("Enter")
    ready(page)
    expect(line).to_have_value("225.5")
    expect(page.get_by_text("Last 3 Games", exact=True)).to_be_visible()

    nav.get_by_role("link", name="Parlay Builder").click()
    ready(page)
    page.get_by_role("combobox", name="Select props to combine", exact=False).click()
    for _ in range(2):
        page.get_by_role("option").first.click()
        ready(page)
    expect(page.get_by_role("heading", name="Parlay Summary", exact=False)).to_be_visible()
    page.get_by_role("button", name="Export Parlay Summary", exact=False).click()
    ready(page)
    assert b"2 Legs" in download(page, "📥 Download Summary")

    nav.get_by_role("link", name="Model Performance").click()
    ready(page)
    expect(page.get_by_role("heading", name="Model Performance Dashboard", exact=False)).to_be_visible()
    page.get_by_role("radio", name="Historical Trends").check()
    ready(page)
    expect(page.get_by_role("heading", name="Historical Performance Trends", exact=False)).to_be_visible()
    expect(page.locator(".js-plotly-plot").first).to_be_visible(timeout=30_000)
    page.get_by_role("radio", name="ROI Analysis").check()
    ready(page)
    expect(page.get_by_role("heading", name="ROI Analysis", exact=False).first).to_be_visible()

    page.goto(f"{url}/?game=2025_22_SEA_NE")
    ready(page)
    expect(page.get_by_text("New England Patriots", exact=False).first).to_be_visible()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--chromium", help="Path to an installed Chrome or Edge binary")
    parser.add_argument("--full-history", action="store_true", help="Load and filter the complete play-by-play archive")
    args = parser.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.chromium)
        smoke(browser.new_page(viewport={"width": 1440, "height": 1000}), args.url.rstrip("/"), args.full_history)
    print("React browser smoke tests passed.")
