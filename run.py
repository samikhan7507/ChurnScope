#!/usr/bin/env python3
"""One command to run ChurnScope:   python run.py      (Windows: double-click start.bat)

It installs missing packages, creates backend/.env if needed, trains the model on the first run,
starts the API (port 8000) and the web app (port 8080) and opens your browser.
Press Ctrl+C to stop. Options (environment variables): WEB_PORT, API_PORT, NO_BROWSER=1
"""
import functools
import http.server
import mimetypes
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND, FRONTEND = ROOT / "backend", ROOT / "frontend"
API_PORT, WEB_PORT = int(os.getenv("API_PORT", "8000")), int(os.getenv("WEB_PORT", "8080"))
mimetypes.add_type("application/manifest+json", ".webmanifest")
mimetypes.add_type("text/javascript", ".js")


def say(msg):
    print(f"[ChurnScope] {msg}", flush=True)


def ensure_python():
    if sys.version_info < (3, 10):
        sys.exit("ChurnScope needs Python 3.10 or newer: https://www.python.org/downloads/")


def ensure_packages():
    try:
        import flask, jwt, joblib, pandas, sklearn, yaml  # noqa: F401, E401
        return
    except ImportError:
        pass
    say("Installing required packages (first run only, about a minute)...")
    cmd = [sys.executable, "-m", "pip", "install", "-r", str(BACKEND / "requirements.txt")]
    if subprocess.call(cmd) != 0:
        sys.exit("Package install failed. Try: python -m venv .venv, activate it, then run this again.")


def ensure_env():
    env = BACKEND / ".env"
    if env.exists():
        return
    password = secrets.token_urlsafe(9)
    example = (BACKEND / ".env.example").read_text()
    lines = []
    for line in example.splitlines():
        if line.startswith("SECRET_KEY="):
            line = f"SECRET_KEY={secrets.token_hex(32)}"
        elif line.startswith("ADMIN_EMAIL="):
            line = "ADMIN_EMAIL=admin@example.com"
        elif line.startswith("ADMIN_PASSWORD="):
            line = f"ADMIN_PASSWORD={password}"
        lines.append(line)
    env.write_text("\n".join(lines) + "\n")
    say("Created backend/.env with a new admin account:")
    say(f"    email: admin@example.com    password: {password}    (edit backend/.env to change)")


def ensure_model():
    code = subprocess.call([sys.executable, "scripts/bootstrap.py"], cwd=BACKEND)
    if code != 0:
        sys.exit("Could not prepare the model. See the messages above.")


class WebHandler(http.server.SimpleHTTPRequestHandler):
    """Static files for the frontend. config.js is generated so the app finds the API on any port."""

    def do_GET(self):
        if self.path.split("?")[0] == "/js/config.js":
            body = ("window.CHURNSCOPE = { apiBase: location.protocol + '//' + location.hostname + ':"
                    + str(API_PORT) + "' };").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args):
        pass


def wait_for(url, seconds=60):
    end = time.time() + seconds
    while time.time() < end:
        try:
            urllib.request.urlopen(url, timeout=2)
            return True
        except Exception:
            time.sleep(0.4)
    return False


def main():
    ensure_python()
    ensure_packages()
    ensure_env()
    ensure_model()

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # closing the window / `kill` also stops the API
    origins = ",".join(f"http://{h}:{p}" for p in (WEB_PORT, 5173) for h in ("localhost", "127.0.0.1"))
    env = {**os.environ, "ALLOWED_ORIGINS": origins}
    api = subprocess.Popen([sys.executable, "-m", "flask", "--app", "wsgi", "run", "--port", str(API_PORT)],
                           cwd=BACKEND, env=env)
    handler = functools.partial(WebHandler, directory=str(FRONTEND))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", WEB_PORT), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        if not wait_for(f"http://127.0.0.1:{API_PORT}/api/health"):
            sys.exit("The API did not start. See the messages above.")
        url = f"http://localhost:{WEB_PORT}"
        say(f"Ready: {url}   (API: http://localhost:{API_PORT})   Press Ctrl+C to stop.")
        if os.getenv("NO_BROWSER") != "1":
            webbrowser.open(url)
        api.wait()
    except KeyboardInterrupt:
        say("Stopping...")
    finally:
        server.shutdown()
        api.terminate()


if __name__ == "__main__":
    main()
