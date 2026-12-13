"""Boundary tests for the local research workspace."""

import json
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

from research_app import RunStore, make_handler


class LocalBoundaryTests(unittest.TestCase):
    def test_all_routes_reject_foreign_host_and_origin(self):
        with TemporaryDirectory() as root:
            handler = make_handler(RunStore(Path(root)), fixture=True)
            with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                try:
                    for method, path in (
                        ("GET", "/api/runs"),
                        ("GET", "/api/runs/" + "0" * 32),
                        ("POST", "/api/analyze"),
                        ("POST", "/api/review-saved"),
                        ("POST", "/api/discovery/plan"),
                        ("POST", "/api/v2/start"),
                    ):
                        for header in ("Host", "Origin"):
                            with self.subTest(path=path, header=header):
                                self.request(server, method, path, {header: "https://example.invalid"}, 403)
                    self.request(server, "GET", "/api/runs", {}, 200)
                    token = json.loads(self.request(server, "GET", "/api/v2/config", {}, 200))["csrf"]
                    for path in ("/api/analyze", "/api/review-saved", "/api/discovery/plan", "/api/v2/start"):
                        with self.subTest(path=path):
                            self.request(server, "POST", path, {}, 403)
                            self.request(server, "POST", path, {"X-Research-CSRF": "wrong"}, 403)
                            self.request(server, "POST", path, {"X-Research-CSRF": token}, 400)
                finally:
                    server.shutdown()
                    thread.join()

    def request(self, server, method, path, headers, status):
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
        try:
            connection.request(method, path, "{}", {"Content-Type": "application/json", **headers})
            response = connection.getresponse()
            self.assertEqual(response.status, status)
            return response.read()
        finally:
            connection.close()
