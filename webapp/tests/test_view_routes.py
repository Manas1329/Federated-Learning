import asyncio
import os
import unittest
from unittest.mock import patch

from starlette.requests import Request

from webapp.routes.view_routes import login_page, root


class ViewTemplateCompatibilityTests(unittest.TestCase):
    def test_login_page_renders_with_installed_starlette_signature(self):
        scope = {
            "type": "http",
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/login",
            "raw_path": b"/login",
            "query_string": b"",
            "headers": [],
            "server": ("testserver", 80),
            "client": ("testclient", 123),
            "root_path": "",
        }

        response = asyncio.run(login_page(Request(scope), None))

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Welcome Back", response.body)

    def test_root_redirects_to_the_new_frontend_by_default(self):
        with patch.dict(os.environ, {"FRONTEND_URL": ""}):
            response = asyncio.run(root(Request(self._request_scope("/")), None))

        self.assertEqual(response.headers["location"], "http://testserver:5173/")

    def test_root_supports_a_separately_hosted_frontend(self):
        with patch.dict(os.environ, {"FRONTEND_URL": "https://frontend.example/app"}):
            response = asyncio.run(root(Request(self._request_scope("/")), None))

        self.assertEqual(response.headers["location"], "https://frontend.example/app")

    @staticmethod
    def _request_scope(path):
        raw_path = path.encode()
        return {
            "type": "http",
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": path,
            "raw_path": raw_path,
            "query_string": b"",
            "headers": [],
            "server": ("testserver", 80),
            "client": ("testclient", 123),
            "root_path": "",
        }


if __name__ == "__main__":
    unittest.main()
