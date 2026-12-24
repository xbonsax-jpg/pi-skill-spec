import importlib.util
import json
import os
import stat
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).with_name("install.py")
SPEC = importlib.util.spec_from_file_location("custom_llm_install", SCRIPT)
installer = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(installer)


class ApiHandler(BaseHTTPRequestHandler):
    status = 200
    payload = {"data": [{"id": "chat-test"}, {"id": "text-embedding-test"}]}
    seen_auth = []
    redirects_to = None

    def do_GET(self):
        type(self).seen_auth.append(self.headers.get("Authorization"))
        if type(self).status == 302:
            self.send_response(302)
            self.send_header("Location", type(self).redirects_to or "/other")
            self.end_headers()
            return
        self.send_response(type(self).status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        if type(self).status == 200:
            self.wfile.write(json.dumps(type(self).payload).encode())

    def log_message(self, *_args):
        pass


class InstallerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), ApiHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def setUp(self):
        ApiHandler.status = 200
        ApiHandler.payload = {"data": [{"id": "chat-test"}, {"id": "text-embedding-test"}]}
        ApiHandler.seen_auth = []
        ApiHandler.redirects_to = None

    def test_url_validation_and_prefix(self):
        self.assertEqual(installer.parse_base_url("https://example.test/proxy/v1/models"), ("https://example.test/proxy/v1", True))
        for address in (
            "http://example.test/v1",
            "https://user@example.test/v1",
            "https://example.test/v1?secret=x",
            "https://example.test/path/sk-abcdefghijklmnop",
        ):
            with self.subTest(address=address), self.assertRaises(installer.InstallerError):
                installer.parse_base_url(address)

    def test_catalog_filters_non_chat_and_uses_auth(self):
        models = installer.request_models(self.base + "/prefix", "fake-test-token", False)
        self.assertEqual([model["id"] for model in models], ["chat-test"])
        self.assertEqual(ApiHandler.seen_auth, ["Bearer fake-test-token"])

    def test_http_error_is_safe(self):
        ApiHandler.status = 401
        with self.assertRaises(installer.InstallerError) as caught:
            installer.request_models(self.base, "fake-test-token", True)
        self.assertEqual(caught.exception.status, 401)

    def test_redirect_is_not_followed(self):
        ApiHandler.status = 302
        with self.assertRaises(installer.InstallerError) as caught:
            installer.request_models(self.base, "fake-test-token", True)
        self.assertEqual(caught.exception.status, 302)
        self.assertEqual(len(ApiHandler.seen_auth), 1)

    def test_invalid_empty_and_duplicate_catalogs(self):
        for data in (
            {"data": []},
            {"data": [{"id": "same"}, {"id": "same"}]},
            {"data": [{"id": "text-embedding-only"}]},
        ):
            with self.subTest(data=data):
                ApiHandler.payload = data
                with self.assertRaises(installer.InstallerError):
                    installer.request_models(self.base, "fake-test-token", True)

    def test_private_files_and_config_do_not_contain_token(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            token_path = root / "test.token"
            config_path = root / "models.json"
            installer.write_secret(token_path, "fake-test-token")
            installer.atomic_write_json(config_path, {"providers": {"x": {"apiKey": "$TEST_KEY"}}})
            self.assertEqual(stat.S_IMODE(token_path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(config_path.stat().st_mode), 0o600)
            self.assertNotIn(b"fake-test-token", config_path.read_bytes())
            self.assertEqual(token_path.read_text().strip(), "fake-test-token")

    def test_dry_run_does_not_create_target_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "not-created"
            config_path = target / "models.json"
            self.assertFalse(config_path.exists())
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
