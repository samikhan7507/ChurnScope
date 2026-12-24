"""Browser smoke test: starts the API + static frontend, drives the real UI with Playwright.

    pip install playwright && playwright install chromium
    python e2e/ui_smoke.py            # screenshots land in e2e/screenshots/
"""
# ruff: noqa: E501
import csv
import io
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
API_PORT, WEB_PORT = 8011, 5183
API, WEB = f"http://127.0.0.1:{API_PORT}", f"http://127.0.0.1:{WEB_PORT}"
ADMIN, PW = "e2e-admin@example.com", "e2e-password-123"
SHOTS = ROOT / "e2e" / "screenshots"
SHOTS.mkdir(parents=True, exist_ok=True)


def wait_http(url, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(url, timeout=2)
            return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError(f"timeout waiting for {url}")


def sample_csv():
    src = ROOT / "backend" / "data" / "raw" / "telco_churn.csv"
    if not src.exists():
        return None
    with open(src, newline="") as fh:
        rows = list(csv.DictReader(fh))[:40]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def main():
    tmp = tempfile.mkdtemp()
    env = {**os.environ, "APP_ENV": "development", "SECRET_KEY": "e2e-secret-" + "x" * 40,
           "ADMIN_EMAIL": ADMIN, "ADMIN_PASSWORD": PW, "DATABASE_PATH": f"{tmp}/e2e.db",
           "ALLOWED_ORIGINS": WEB, "GOOGLE_CLIENT_ID": "", "LOG_LEVEL": "WARNING"}
    # the repo's .env must not leak into the test run
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    procs = [
        subprocess.Popen([sys.executable, "-m", "flask", "--app", "wsgi", "run", "--port", str(API_PORT)],
                         cwd=ROOT / "backend", env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL),
        subprocess.Popen([sys.executable, str(ROOT / "e2e" / "static_server.py"), str(WEB_PORT),
                          str(ROOT / "frontend"), API], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL),
    ]
    problems: list[str] = []
    try:
        wait_http(f"{API}/api/health")
        wait_http(WEB)
        with sync_playwright() as p:
            browser = p.chromium.launch()
            ctx = browser.new_context(viewport={"width": 1280, "height": 900})
            page = ctx.new_page()
            page.on("pageerror", lambda e: problems.append(f"pageerror: {e}"))
            page.on("console", lambda m: m.type == "error" and not any(x in m.text for x in ("gsi", "status of 401", "status of 422")) and problems.append(f"console: {m.text}"))
            page.route("**/js/config.js", lambda r: r.fulfill(
                body=f'window.CHURNSCOPE={{apiBase:"{API}"}};', content_type="text/javascript"))

            def shot(pg, name, full=True):
                pg.evaluate("document.getElementById('toasts') && (document.getElementById('toasts').innerHTML = '')")
                pg.screenshot(path=str(SHOTS / name), full_page=full)

            def check(cond, msg):
                print(("PASS " if cond else "FAIL ") + msg)
                if not cond:
                    problems.append(msg)

            # ---- login ----
            page.goto(WEB)
            page.wait_for_selector("#login-form")
            check(page.locator("#google-slot button[disabled]").count() == 1, "login shows a clear (disabled) Google button when not configured")
            shot(page, "01-login.png", False)
            page.fill("#email", ADMIN)
            page.fill("#password", "wrong-password")
            page.click("button[type=submit]")
            page.wait_for_selector(".alert.error")
            check("Invalid email or password" in page.inner_text("#err"), "wrong password shows a friendly error")
            page.fill("#password", PW)
            page.click("button[type=submit]")
            page.wait_for_selector(".sidebar .nav-item")
            check(page.locator(".sidebar .nav-item", has_text="Admin").count() == 1, "admin sees the Admin item in the sidebar")
            check(page.evaluate("getComputedStyle(document.querySelector('.nav-item.active')).display") == "flex", "sidebar highlights the current page")

            # ---- predict ----
            page.click("#go")
            page.wait_for_selector(".gauge")
            txt = page.inner_text("#result")
            check("in 100" in txt and "Why this score" in txt, "predict shows plain-language result + drivers")
            shot(page, "02-predict.png")
            page.click('label.seg-opt:has(input[name="InternetService"][value="No"])')
            check(page.is_disabled('input[name="TechSupport"][value="No"]') and page.is_checked('input[name="TechSupport"][value="No internet service"]'),
                  "no-internet disables add-on services")
            page.click('label.seg-opt:has(input[name="InternetService"][value="DSL"])')
            check(not page.is_disabled('input[name="TechSupport"][value="No"]'), "add-ons re-enable with internet")
            page.fill("#f-tenure", "")
            page.click("#go")
            page.wait_for_selector(".field.error")
            check("Required" in page.inner_text('[data-f="tenure"] .msg'), "empty tenure shows a field error")
            page.click("#ex-leave")
            page.fill("#f-tenure", "12")
            check(page.input_value("#f-TotalCharges") == "956.4", "total billed follows months x monthly charge")
            page.fill("#f-TotalCharges", "100")
            page.fill("#f-tenure", "20")
            check(page.input_value("#f-TotalCharges") == "100", "a total typed by the user is not overwritten")
            page.click("#go")
            page.wait_for_selector("#result .banner")
            check("far from" in page.inner_text("#result .banner"), "inconsistent total shows a warning")
            page.click("#ex-stay")
            page.click("#go")
            page.wait_for_selector(".gauge")
            check("risk" in page.inner_text("#result"), "example customer predicts")

            # ---- batch ----
            page.click('.sidebar a.nav-item:has-text("Batch upload")')
            page.wait_for_selector("#drop")
            data = sample_csv()
            if data:
                page.set_input_files("#file", files=[{"name": "customers.csv", "mimeType": "text/csv", "buffer": data.encode()}])
                page.wait_for_selector("text=Highest-risk customers")
                check("Customers scored" in page.inner_text("#out"), "batch upload shows summary")
                shot(page, "03-batch.png")
            with page.expect_download() as dl:
                page.click("#tpl")
            check(dl.value.suggested_filename == "churnscope_template.csv", "template downloads")

            # ---- model ----
            page.click('.sidebar a.nav-item:has-text("Model performance")')
            page.wait_for_selector("#explore .tile")
            check("ROC-AUC" in page.inner_text("main"), "model page shows metrics")
            before = page.inner_text("#explore")
            page.evaluate("""() => { const s = document.querySelector('#thr'); s.value = 0.5; s.dispatchEvent(new Event('input')); }""")
            check(page.inner_text("#explore") != before, "threshold slider recomputes live")
            shot(page, "04-model.png")

            # ---- install / PWA + palette ----
            check(page.evaluate("getComputedStyle(document.querySelector('button.primary')).backgroundColor") != "", "primary button rendered")
            page.click("#how-install")
            page.wait_for_selector("dialog[open]")
            check("Install ChurnScope" in page.inner_text("dialog"), "How-to-install help opens")
            page.click("dialog button.primary")
            man = page.request.get(f"{WEB}/manifest.webmanifest")
            icons = man.json().get("icons", [])
            check(man.ok and len(icons) >= 3, "web app manifest is served with icons")
            check(page.request.get(f"{WEB}/icons/icon-512.png").ok, "app icon is served")
            for _ in range(20):
                if page.evaluate("navigator.serviceWorker.getRegistration().then(r => !!r)"):
                    break
                page.wait_for_timeout(250)
            check(page.evaluate("navigator.serviceWorker.getRegistration().then(r => !!r)"), "service worker is registered (installable app)")
            nonblue = page.evaluate("""() => {
                const bad = [];
                for (const el of document.querySelectorAll('*')) {
                    const cs = getComputedStyle(el);
                    for (const prop of ['backgroundColor', 'color', 'borderTopColor']) {
                        const m = cs[prop].match(/rgba?\\((\\d+), (\\d+), (\\d+)/);
                        if (m) { const [r, g, b] = [+m[1], +m[2], +m[3]]; if (b > r + 40 && b > g + 20 && b > 120) bad.push(prop + ':' + cs[prop]); }
                    }
                }
                return bad.slice(0, 5);
            }""")
            check(not nonblue, f"no blue colours on screen {nonblue}")

            # ---- history + admin ----
            page.click('.sidebar a.nav-item:has-text("History")')
            page.wait_for_selector("text=Single predictions")
            check(page.locator("tbody tr").count() >= 1, "history lists the predictions just made")
            page.click('.sidebar a.nav-item:has-text("Admin")')
            page.wait_for_selector("text=People")
            check(ADMIN in page.inner_text("main"), "admin page lists users")
            shot(page, "05-admin.png")

            # ---- XSS: a hostile customerID in an uploaded CSV must show as text, never run ----
            if data:
                lines = data.splitlines()
                hostile = lines[0] + "\n" + lines[1].replace(lines[1].split(",")[0], '<img src=x onerror="window.__xss=1">', 1)
                page.click('.sidebar a.nav-item:has-text("Batch upload")')
                page.wait_for_selector("#drop")
                page.set_input_files("#file", files=[{"name": "evil.csv", "mimeType": "text/csv", "buffer": hostile.encode()}])
                page.wait_for_selector("text=Highest-risk customers")
                check("onerror" in page.inner_text("#out"), "hostile customerID is displayed as plain text")
                check(page.evaluate("window.__xss") is None, "hostile customerID did not execute (XSS)")

            # ---- mobile ----
            m = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2)
            mp = m.new_page()
            mp.route("**/js/config.js", lambda r: r.fulfill(
                body=f'window.CHURNSCOPE={{apiBase:"{API}"}};', content_type="text/javascript"))
            mp.goto(WEB)
            mp.wait_for_selector("#login-form")
            shot(mp, "06-mobile-login.png", False)
            mp.fill("#email", ADMIN)
            mp.fill("#password", PW)
            mp.click("button[type=submit]")
            mp.wait_for_selector(".fields")
            check(mp.is_visible("#menu") and mp.evaluate("document.getElementById('sidebar').getBoundingClientRect().right <= 0"), "mobile: menu button shown, sidebar tucked away")
            mp.click("#menu")
            mp.wait_for_selector(".sidebar.open")
            mp.wait_for_timeout(450)  # let the slide-in animation finish
            shot(mp, "08-mobile-menu.png", False)
            mp.click(".scrim", position={"x": 370, "y": 400})
            mp.wait_for_selector(".sidebar:not(.open)", state="attached")
            overflow = mp.evaluate("document.documentElement.scrollWidth > window.innerWidth + 1")
            check(not overflow, "mobile predict page has no horizontal overflow")
            shot(mp, "07-mobile-predict.png")

            # ---- logout ----
            page.click("#logout")
            page.wait_for_selector("#login-form")
            check(page.evaluate("sessionStorage.getItem('cs_token')") is None, "sign out clears the session")
            browser.close()
    finally:
        for pr in procs:
            pr.terminate()
    print("\nRESULT:", "FAILED" if problems else "ALL OK")
    for pmsg in problems:
        print(" -", pmsg)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
