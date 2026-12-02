"""Tests for server-side persistent background inference jobs (/api/jobs*)."""
import http.client
import json
import shutil
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from serve import test_parallel as tp
from serve.bg_jobs import BackgroundJob, BackgroundJobManager


class BackgroundJobUnitTests(unittest.TestCase):
    def test_seq_zero_wait_events_does_not_spin(self):
        job = BackgroundJob(title="unit")
        needs_snap, evs, done = job.wait_events(0, timeout=0.05, need_initial=True)
        self.assertTrue(needs_snap)
        self.assertEqual(evs, [])
        self.assertFalse(done)

        t0 = time.monotonic()
        needs_snap2, evs2, done2 = job.wait_events(0, timeout=0.05, need_initial=False)
        elapsed = time.monotonic() - t0
        self.assertFalse(needs_snap2)
        self.assertEqual(evs2, [])
        self.assertFalse(done2)
        self.assertGreaterEqual(elapsed, 0.03)

    def test_persistence_marks_active_job_error_on_restart(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            mgr = BackgroundJobManager(tmp)
            job = mgr.create(chat_id="c1", title="In flight", prompt_preview="hi", model="m")
            job.apply_chunk({"choices": [{"delta": {"content": "partial answer"}}]})
            mgr.persist(job, force=True)

            # Simulate restart loading from disk while job was still generating
            mgr2 = BackgroundJobManager(tmp)
            restored = mgr2.get(job.id)
            self.assertIsNotNone(restored)
            self.assertEqual(restored.status, "error")
            self.assertEqual(restored.content, "partial answer")
            self.assertIn("restarted", (restored.error or "").lower())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class BackgroundJobHttpTests(tp.FakeEngineCase):
    def _req(self, method: str, path: str, body=None, headers=None):
        hdrs = dict(headers or {})
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8") if isinstance(body, (dict, list)) else body
            hdrs.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(self.base + path, data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", "replace")
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = raw
            return e.code, parsed

    def test_disconnect_keeps_job_running_and_resumes_cleanly(self):
        self.start(0)
        state_dir = Path(self.tmp.name) / "state"
        self.svc.configure_webui_state(state_dir)

        code, created = self._req(
            "POST",
            "/api/jobs",
            {
                "messages": [{"role": "user", "content": "LONGREPLY please"}],
                "max_tokens": 64,
                "reasoning_effort": "none",
                "ikisugi_chat_id": "chat-abc",
            },
        )
        self.assertEqual(code, 201, created)
        job_id = created["job"]["id"]

        # Open SSE stream, read snapshot + at least 1 chunk, then abruptly disconnect socket!
        parsed = urlparse(self.base)
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=15)
        conn.request("GET", f"/api/jobs/{job_id}/stream?after=0")
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)

        last_seq = 0
        got_chunk = False
        while True:
            raw = resp.fp.readline()
            if not raw:
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            ev = json.loads(payload)
            last_seq = max(last_seq, int(ev.get("seq") or 0))
            if ev.get("type") == "chunk" and ev.get("content"):
                got_chunk = True
                break
        self.assertTrue(got_chunk, "expected at least one content chunk before closing socket")
        resp.close()
        conn.close()

        # Reconnect from last_seq and read to completion
        conn2 = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=15)
        conn2.request("GET", f"/api/jobs/{job_id}/stream?after={last_seq}")
        resp2 = conn2.getresponse()
        self.assertEqual(resp2.status, 200)
        saw_done_marker = False
        saw_done_ev = False
        while True:
            raw = resp2.fp.readline()
            if not raw:
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                saw_done_marker = True
                break
            ev = json.loads(payload)
            if ev.get("seq"):
                self.assertGreater(int(ev["seq"]), last_seq)
                last_seq = int(ev["seq"])
            if ev.get("type") in ("done", "snapshot"):
                if ev.get("type") == "done" or (ev.get("job") or {}).get("status") == "completed":
                    saw_done_ev = True
        conn2.close()
        resp2.close()
        self.assertTrue(saw_done_marker and saw_done_ev)

        code2, snap_wrap = self._req("GET", f"/api/jobs/{job_id}")
        self.assertEqual(code2, 200)
        snap = snap_wrap["job"]
        self.assertEqual(snap["status"], "completed")
        self.assertEqual(snap["chat_id"], "chat-abc")
        self.assertEqual(snap["content"], "ok, " + "la " * 15 + "done.")
        self.assertTrue((state_dir / "jobs" / f"{job_id}.json").is_file())

    def test_explicit_cancel_and_delete_lifecycle(self):
        self.start(0)
        self.svc.configure_webui_state(Path(self.tmp.name) / "state")

        code, created = self._req(
            "POST",
            "/api/jobs",
            {
                "messages": [{"role": "user", "content": "LONGREPLY slow output"}],
                "max_tokens": 64,
                "reasoning_effort": "none",
            },
        )
        self.assertEqual(code, 201)
        job_id = created["job"]["id"]

        # Wait for first content delta so job is actively generating
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            _, snap = self._req("GET", f"/api/jobs/{job_id}")
            if snap["job"]["delta_chunks"] >= 1:
                break
            time.sleep(0.03)

        # Cannot delete while running
        c_del, _ = self._req("DELETE", f"/api/jobs/{job_id}")
        self.assertEqual(c_del, 409)
        c_del2, _ = self._req("POST", f"/api/jobs/{job_id}/delete", {})
        self.assertEqual(c_del2, 409)

        # Cancel explicitly
        c_can, can_body = self._req("POST", f"/api/jobs/{job_id}/cancel", {"interrupted": True})
        self.assertEqual(c_can, 200)
        self.assertTrue(can_body["ok"])

        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            _, snap = self._req("GET", f"/api/jobs/{job_id}")
            if not snap["job"]["active"]:
                break
            time.sleep(0.03)

        _, final = self._req("GET", f"/api/jobs/{job_id}")
        self.assertEqual(final["job"]["status"], "stopped")
        self.assertTrue(final["job"]["interrupted"])

        # Delete works once finished
        c_del3, _ = self._req("DELETE", f"/api/jobs/{job_id}")
        self.assertEqual(c_del3, 200)
        c_gone, _ = self._req("GET", f"/api/jobs/{job_id}")
        self.assertEqual(c_gone, 404)

    def test_foreign_origin_rejected_and_v1_disconnect_cancels(self):
        self.start(0)
        self.svc.configure_webui_state(Path(self.tmp.name) / "state")

        evil = {"Origin": "https://evil.example"}
        c1, _ = self._req("GET", "/api/jobs", headers=evil)
        self.assertEqual(c1, 403)
        c2, _ = self._req("POST", "/api/jobs", {"messages": [{"role": "user", "content": "hi"}]}, headers=evil)
        self.assertEqual(c2, 403)

        # Existing /v1/chat/completions still cancels on disconnect!
        parsed = urlparse(self.base)
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=15)
        body = json.dumps({
            "messages": [{"role": "user", "content": "LONGREPLY " + ("read this slowly " * 120)}],
            "max_tokens": 64,
            "reasoning_effort": "none",
            "stream": True,
        }).encode()
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        # Wait until at least one SSE chunk or keep-alive arrives, then actually close kernel socket FD
        resp.fp.readline()
        resp.close()
        conn.close()

        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if not getattr(self.engine, "busy", False) and self.svc.history:
                break
            time.sleep(0.03)
        self.assertTrue(self.svc.history, "expected cancelled /v1 request to settle into history")
        self.assertIn(self.svc.history[-1]["finish"], ("disconnect", "cancel"))
        self.assertLess(self.svc.history[-1].get("output_tokens", 0), 40)


if __name__ == "__main__":
    unittest.main()
