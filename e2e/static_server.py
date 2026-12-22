"""Static file server that sends the SAME Content-Security-Policy as the production nginx config.
usage: python static_server.py PORT DIRECTORY API_ORIGIN"""
import functools
import http.server
import sys

PORT, DIRECTORY, API_ORIGIN = int(sys.argv[1]), sys.argv[2], sys.argv[3]
CSP = ("default-src 'self'; script-src 'self' https://accounts.google.com/gsi/client; "
       "style-src 'self' 'unsafe-inline' https://accounts.google.com/gsi/style; img-src 'self' data: https:; "
       f"font-src 'self'; connect-src 'self' {API_ORIGIN} https://accounts.google.com/gsi/; "
       "frame-src https://accounts.google.com/gsi/; frame-ancestors 'none'; base-uri 'self'; "
       "form-action 'self'; object-src 'none'")


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def log_message(self, *a):
        pass


http.server.ThreadingHTTPServer(("127.0.0.1", PORT), functools.partial(Handler, directory=DIRECTORY)).serve_forever()
