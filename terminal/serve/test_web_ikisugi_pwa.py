"""Tests for IKISUGI PWA assets, manifest, service worker, Obsidian UI markup, Web Push routes, and JS syntax."""
import json
import shutil
import subprocess
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve import test_parallel as tp
from serve.webpush import WebPushStore

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"


class WebPushStoreTests(unittest.TestCase):
    def test_store_roundtrip_without_network(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            store = WebPushStore(tmp)
            prefs = store.save_prefs({"job_done": False, "job_error": True})
            self.assertEqual(prefs, {"job_done": False, "job_error": True})
            self.assertEqual(store.load_prefs(), {"job_done": False, "job_error": True})

            sub = {
                "endpoint": "https://push.example/sub/123",
                "keys": {"p256dh": "BTestKey", "auth": "AuthSecret"},
            }
            self.assertEqual(store.save_subscription(sub), 1)
            self.assertEqual(len(store.load_subscriptions()), 1)
            self.assertEqual(store.save_subscription(sub), 1)
            self.assertEqual(store.clear_all_subscriptions(), 1)
            self.assertEqual(store.load_subscriptions(), [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class IkisugiPwaAssetsAndHttpTests(tp.FakeEngineCase):
    def _get_raw(self, path: str):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return r.status, dict(r.headers), r.read()

    def _post_json(self, path: str, body, headers=None):
        hdrs = dict(headers or {})
        hdrs.setdefault("Content-Type", "application/json")
        data = json.dumps(body).encode("utf-8") if isinstance(body, (dict, list)) else body
        req = urllib.request.Request(self.base + path, data=data, headers=hdrs, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    def test_pwa_routes_html_and_push_api(self):
        self.start(0)
        self.svc.api_monitor = True
        self.svc.configure_webui_state(Path(self.tmp.name) / "state")

        # Main index
        code, _, raw_html = self._get_raw("/")
        self.assertEqual(code, 200)
        html = raw_html.decode("utf-8")
        self.assertIn("<title>IKISUGI</title>", html)
        self.assertIn('data-theme="dark"', html)
        self.assertIn('id="view-jobs"', html)
        self.assertIn('class="ik-tabbar"', html)
        self.assertIn('id="ikTelemetryChart"', html)
        self.assertIn('web/ikisugi.js', html)

        # Manifests
        for mpath in ("/manifest.webmanifest", "/site.webmanifest"):
            code, hdrs, raw_m = self._get_raw(mpath)
            self.assertEqual(code, 200)
            self.assertIn("application/manifest+json", hdrs.get("Content-Type", ""))
            manifest = json.loads(raw_m.decode("utf-8"))
            self.assertEqual(manifest["name"], "IKISUGI")
            self.assertEqual(manifest["display"], "standalone")
            self.assertEqual(manifest["background_color"], "#09090b")
            self.assertEqual(manifest["theme_color"], "#09090b")

        # Service Worker
        code, hdrs, raw_sw = self._get_raw("/sw.js")
        self.assertEqual(code, 200)
        self.assertIn("javascript", hdrs.get("Content-Type", ""))
        self.assertEqual(hdrs.get("Service-Worker-Allowed"), "/")
        self.assertIn("ikisugi-open-job", raw_sw.decode("utf-8"))

        # Icons & favicon
        for icon_path in ("/icon-192.png", "/icon-512.png"):
            code, hdrs, raw_png = self._get_raw(icon_path)
            self.assertEqual(code, 200)
            self.assertEqual(hdrs.get("Content-Type"), "image/png")
            self.assertTrue(raw_png.startswith(b"\x89PNG\r\n\x1a\n"))

        code, hdrs, raw_svg = self._get_raw("/favicon.svg")
        self.assertEqual(code, 200)
        self.assertIn("image/svg+xml", hdrs.get("Content-Type", ""))
        self.assertIn("<svg", raw_svg.decode("utf-8"))

        # Health keeps service="strata" and advertises app="ikisugi", background_jobs=True
        code, _, raw_h = self._get_raw("/health")
        self.assertEqual(code, 200)
        h = json.loads(raw_h.decode("utf-8"))
        self.assertEqual(h["service"], "strata")
        self.assertEqual(h["app"], "ikisugi")
        self.assertTrue(h["background_jobs"])

        # API monitor branding
        code, _, raw_mon = self._get_raw("/api-monitor")
        self.assertEqual(code, 200)
        self.assertIn("IKISUGI", raw_mon.decode("utf-8"))

        # Push endpoints + _own_page checks
        code, _, raw_vk = self._get_raw("/api/push/vapid-key")
        self.assertEqual(code, 200)
        vk = json.loads(raw_vk.decode("utf-8"))
        self.assertIn("supported", vk)
        self.assertIn("prefs", vk)

        c415, _ = self._post_json("/api/push/prefs", b"not json", headers={"Content-Type": "text/plain"})
        self.assertEqual(c415, 415)
        c403, _ = self._post_json("/api/push/prefs", {"job_done": False}, headers={"Origin": "https://evil.example"})
        self.assertEqual(c403, 403)

        c200, prefs_res = self._post_json("/api/push/prefs", {"job_done": False, "job_error": True})
        self.assertEqual(c200, 200)
        self.assertEqual(prefs_res["prefs"], {"job_done": False, "job_error": True})

        c_sub, sub_res = self._post_json("/api/push/subscribe", {
            "endpoint": "https://push.example/sub/test",
            "keys": {"p256dh": "BTestKey", "auth": "AuthSecret"},
        })
        self.assertEqual(c_sub, 200)
        self.assertEqual(sub_res["count"], 1)

        c_clr, clr_res = self._post_json("/api/push/clear-all", {})
        self.assertEqual(c_clr, 200)
        self.assertEqual(clr_res["count"], 0)


class JavaScriptSyntaxTests(unittest.TestCase):
    def test_node_check_scripts(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        for rel in ("app.js", "ikisugi.js", "sw.js", "monitor.js"):
            r = subprocess.run([node, "--check", str(WEB / rel)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{rel}: {r.stdout}\n{r.stderr}")


if __name__ == "__main__":
    unittest.main()
