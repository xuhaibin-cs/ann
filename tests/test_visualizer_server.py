import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection

from visualizer.server import VisualizerHandler, VisualizerServer


class QuietHandler(VisualizerHandler):
    def log_message(self, fmt: str, *args: object) -> None:
        pass


class StaticFileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = VisualizerServer(("127.0.0.1", 0), QuietHandler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def get(self, path: str):
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        self.addCleanup(connection.close)
        connection.request("GET", path)
        response = connection.getresponse()
        return response, response.read()

    def test_directories_serve_their_index(self) -> None:
        for path in ("/", "/math/"):
            response, body = self.get(path)
            self.assertEqual(response.status, 200)
            self.assertIn(b"<!doctype html>", body)

    def test_directory_without_slash_redirects(self) -> None:
        response, _ = self.get("/math")
        self.assertEqual((response.status, response.getheader("Location")), (301, "/math/"))

    def test_assets_have_types_and_are_revalidated(self) -> None:
        response, _ = self.get("/math/favicon.svg")
        self.assertEqual(response.getheader("Content-Type"), "image/svg+xml")
        self.assertEqual(response.getheader("Cache-Control"), "no-cache")

    def test_many_parallel_requests_all_succeed(self) -> None:
        paths = ["/", "/app.js", "/styles.css", "/api/state"] * 10
        with ThreadPoolExecutor(len(paths)) as pool:
            statuses = list(pool.map(lambda path: self.get(path)[0].status, paths))
        self.assertEqual(statuses, [200] * len(paths))

    def test_unknown_action_is_not_found(self) -> None:
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        self.addCleanup(connection.close)
        connection.request("POST", "/api/unknown", body="{}")
        self.assertEqual(connection.getresponse().status, 404)

    def test_missing_and_outside_paths_are_not_found(self) -> None:
        for path in ("/missing.js", "/core/", "/../server.py"):
            self.assertEqual(self.get(path)[0].status, 404)


if __name__ == "__main__":
    unittest.main()
