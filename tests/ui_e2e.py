"""Headless-browser end-to-end test of the upload page. Needs a running `fpipe serve` with FPIPE_TOKEN.

Usage: python tests/ui_e2e.py http://127.0.0.1:8765 <token> <image> <screenshot.png>
"""
import sys

from playwright.sync_api import sync_playwright

url, token, image, shot = sys.argv[1:5]
with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page(viewport={"width": 900, "height": 900})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    page.set_input_files("#file", image)  # no token yet -> must be refused
    page.wait_for_selector("text=missing or wrong token", timeout=30000)
    page.fill("#tok", token)
    page.set_input_files("#file", [])
    page.set_input_files("#file", image)
    page.wait_for_selector("p.v", timeout=120000)
    verdict = page.inner_text("p.v")
    rows = page.locator("table tr").count() - 1
    page.screenshot(path=shot, full_page=True)
    b.close()
assert not errors, errors
assert rows >= 1
print(f"UI OK: verdict={verdict} layer_rows={rows} (unauthenticated upload was refused first)")
