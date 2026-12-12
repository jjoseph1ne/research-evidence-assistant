"""Serve the public replay on an explicit, read-only route allowlist."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
from urllib.parse import urlsplit

DOCS = Path(__file__).resolve().parent / "docs"
FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/replay.js": ("replay.js", "text/javascript; charset=utf-8"),
    "/replays.json": ("replays.json", "application/json; charset=utf-8"),
}


def handler(assets):
    class ReplayHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.respond()

        def do_HEAD(self):
            self.respond(head=True)

        def respond(self, head=False):
            route = urlsplit(self.path).path
            if route == "/healthz":
                data, content_type = b"ok\n", "text/plain; charset=utf-8"
            elif route in assets:
                data, content_type = assets[route]
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()
            if not head:
                self.wfile.write(data)

    return ReplayHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=os.environ.get("PORT", "8766"))
    args = parser.parse_args()
    assets = {route: ((DOCS / name).read_bytes(), content_type)
              for route, (name, content_type) in FILES.items()}
    with ThreadingHTTPServer((args.host, args.port), handler(assets)) as server:
        print(f"Replay preview at http://{args.host}:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
