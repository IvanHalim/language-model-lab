"""Exercise the real local playground in Chromium at two viewport sizes. Optional Playwright dependency."""

import argparse
import json
from pathlib import Path
import threading

from playwright.sync_api import sync_playwright, expect
from language_model_lab.server import create_server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("examples/demo_checkpoint"))
    parser.add_argument("--executable", help="Path to a local Chrome or Chromium executable")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    server = create_server(args.checkpoint, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    errors, records = [], []
    try:
        with sync_playwright() as engine:
            browser = engine.chromium.launch(executable_path=args.executable, headless=True)
            for name, width, height in [("desktop", 1280, 900), ("mobile", 390, 844)]:
                page = browser.new_page(viewport={"width": width, "height": height})
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                page.goto(f"http://127.0.0.1:{server.server_port}")
                expect(page.locator("#predictions tr")).to_have_count(12)
                expect(page.locator("#chips .chip")).to_have_count(16)
                expect(page.locator("#contextNote")).to_contain_text("BOS is visible")
                page.locator("#head").select_option("1")
                expect(page.locator("#attentionSummary")).to_contain_text("head 2")
                page.locator("#prompt").fill("<text>🙂" + "a" * 40)
                page.locator("#inspect").click()
                expect(page.locator("#contextNote")).to_contain_text("16 earlier tokens cropped")
                expect(page.locator("#chips .cropped")).to_have_count(15)
                expect(page.locator("#tokenSummary")).to_contain_text("unknown")
                expect(page.locator("#attentionSummary")).to_contain_text("0–31")
                assert page.locator("#chips text").count() == 0
                expect(page.locator("#attention .cell").first).to_have_attribute(
                    "title", "Query 0 (a) → key 0 (a): 100.00%"
                )
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                page.locator("#prompt").fill("")
                page.locator("#inspect").click()
                expect(page.locator("#contextNote")).to_contain_text("uses 1 of 32 slots")
                page.locator("#tokens").fill("401")
                page.locator("#generate").click()
                expect(page.locator("#error")).to_contain_text("400")
                page.locator("#tokens").fill("25")
                page.locator("#prompt").fill("The library was ")
                page.locator("#generate").click()
                expect(page.locator("#generationNote")).to_contain_text("new tokens")
                expect(page.locator("#error")).to_be_hidden()
                sample = page.locator("#output").inner_text()
                page.locator("#generate").click()
                expect(page.locator("#generate")).to_be_enabled()
                expect(page.locator("#output")).to_have_text(sample)
                page.locator("#prompt").scroll_into_view_if_needed()
                page.screenshot(path=args.output / f"{name}.png", full_page=True)
                records.append(
                    {
                        "viewport": [width, height],
                        "context_cropping": True,
                        "beginning_of_document": True,
                        "attention_selection": True,
                        "unknown_chars": True,
                        "error_recovery": True,
                        "repeat_generation": sample,
                        "horizontal_overflow": False,
                    }
                )
                page.close()
            version = browser.version
            browser.close()
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
    if errors:
        raise RuntimeError(errors)
    report = {"browser": version, "checks": records, "page_errors": errors}
    (args.output / "browser.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
