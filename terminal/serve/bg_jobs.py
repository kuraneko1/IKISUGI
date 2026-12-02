"""Server-side persistent background inference jobs for the IKISUGI WebUI.

Unlike /v1/chat/completions (which cancels the engine when the client socket
closes so API clients never waste GPU work), the WebUI submits generations to
POST /api/jobs and attaches to GET /api/jobs/<id>/stream?after=<seq>. Closing
the browser tab, locking a phone screen, or losing Wi-Fi leaves the worker
running to completion on the server; reopening the PWA reconciles and resumes
live streaming from the exact sequence number.
"""
from __future__ import annotations

import collections
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

ACTIVE_STATUSES = ("queued", "loading", "reading", "generating")
TERMINAL_STATUSES = ("completed", "stopped", "error")
VALID_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
MAX_PROMPT_PREVIEW = 16384
MAX_EVENT_RING = 8192


def is_valid_job_id(job_id: str) -> bool:
    return bool(job_id) and bool(VALID_JOB_ID_RE.match(job_id))


def _trim_text(text: str, limit: int) -> str:
    s = str(text or "")
    return s if len(s) <= limit else s[: limit - 1] + "…"


class BackgroundJob:
    """Thread-safe state + bounded incremental SSE event ring for one inference job."""

    def __init__(
        self,
        *,
        job_id: str | None = None,
        chat_id: str = "",
        client_msg_id: str = "",
        title: str = "",
        prompt_preview: str = "",
        model: str = "",
        from_thinking: bool = False,
        projection: bool | None = None,
        status: str = "queued",
        created_at: float | None = None,
    ) -> None:
        now = time.time() if created_at is None else float(created_at)
        self.id = job_id or f"job_{uuid.uuid4().hex[:16]}"
        self.chat_id = str(chat_id or "")
        self.client_msg_id = str(client_msg_id or "")
        self.title = _trim_text(title or "Chat inference", 120)
        self.prompt_preview = _trim_text(prompt_preview, MAX_PROMPT_PREVIEW)
        self.model = str(model or "")
        self.from_thinking = bool(from_thinking)
        self.projection = projection
        self.status = status
        self.created_at = now
        self.started_at: float | None = None
        self.first_token_at: float | None = None
        self.finished_at: float | None = None
        self.updated_at = now
        self.prompt_progress: dict[str, Any] | None = None
        self.content = ""
        self.reasoning = ""
        self.think_secs: float | None = None
        self.tools: list[dict[str, Any]] = []
        self.limit: int | None = None
        self.usage: dict[str, Any] | None = None
        self.timings: dict[str, Any] | None = None
        self.finish_reason: str | None = None
        self.error: str | None = None
        self.interrupted = False
        self.delta_chunks = 0

        self._think_start_perf: float | None = None
        self._first_perf: float | None = None
        self._persist_last_ts = 0.0
        self.seq = 0
        self.events: collections.deque[tuple[int, dict[str, Any]]] = collections.deque(maxlen=MAX_EVENT_RING)
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.cancel_event = threading.Event()

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BackgroundJob:
        job = cls(
            job_id=str(raw.get("id") or f"job_{uuid.uuid4().hex[:16]}"),
            chat_id=str(raw.get("chat_id") or ""),
            client_msg_id=str(raw.get("client_msg_id") or ""),
            title=str(raw.get("title") or "Chat inference"),
            prompt_preview=str(raw.get("prompt_preview") or ""),
            model=str(raw.get("model") or ""),
            from_thinking=bool(raw.get("from_thinking")),
            projection=raw.get("projection"),
            status=str(raw.get("status") or "error"),
            created_at=float(raw.get("created_at") or time.time()),
        )
        job.started_at = raw.get("started_at")
        job.first_token_at = raw.get("first_token_at")
        job.finished_at = raw.get("finished_at")
        job.updated_at = float(raw.get("updated_at") or job.created_at)
        job.prompt_progress = raw.get("prompt_progress")
        job.content = str(raw.get("content") or "")
        job.reasoning = str(raw.get("reasoning") or "")
        job.think_secs = raw.get("think_secs")
        job.tools = list(raw.get("tools") or [])
        job.limit = raw.get("limit")
        job.usage = raw.get("usage")
        job.timings = raw.get("timings")
        job.finish_reason = raw.get("finish_reason")
        job.error = raw.get("error")
        job.interrupted = bool(raw.get("interrupted"))
        job.delta_chunks = int(raw.get("delta_chunks") or 0)
        job.seq = int(raw.get("seq") or 0)
        return job

    def is_active(self) -> bool:
        return self.status in ACTIVE_STATUSES

    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    def _emit_locked(self, payload: dict[str, Any]) -> int:
        self.seq += 1
        ev = {**payload, "seq": self.seq, "job_id": self.id}
        self.events.append((self.seq, ev))
        self.updated_at = time.time()
        self.cond.notify_all()
        return self.seq

    def set_status(self, status: str, **extra: Any) -> None:
        with self.cond:
            if self.is_terminal():
                return
            self.status = status
            now = time.time()
            if status in ("loading", "reading", "generating") and self.started_at is None:
                self.started_at = now
            for k, v in extra.items():
                setattr(self, k, v)
            self._emit_locked({"type": "status", "status": status})

    def _on_tool_locked(self, x: dict[str, Any]) -> None:
        if x.get("event") == "limit":
            self.limit = x.get("max_rounds")
            return
        tid = x.get("id")
        t = next((y for y in self.tools if y.get("id") == tid), None)
        if t is None:
            t = {
                "id": tid,
                "name": x.get("name"),
                "at": len(self.content),
                "rat": len(self.reasoning),
                "state": "writing",
            }
            self.tools.append(t)
        ev = x.get("event")
        if ev == "call":
            t.update(
                {
                    "name": x.get("name"),
                    "server": x.get("server"),
                    "tool": x.get("tool"),
                    "arguments": x.get("arguments"),
                    "round": x.get("round"),
                    "state": "running",
                }
            )
        elif ev == "result":
            t.update(
                {
                    "result": x.get("text"),
                    "ok": x.get("ok"),
                    "chars": x.get("chars"),
                    "truncated": x.get("truncated"),
                    "ms": x.get("ms"),
                    "images": x.get("images") or [],
                    "vision": x.get("vision") is True,
                    "state": "skipped" if x.get("skipped") else ("done" if x.get("ok") else "error"),
                }
            )

    def apply_chunk(self, chunk: dict[str, Any]) -> None:
        with self.cond:
            if self.is_terminal():
                return
            now = time.time()
            perf = time.perf_counter()
            if self.started_at is None:
                self.started_at = now

            ev: dict[str, Any] = {}
            if chunk.get("prompt_progress") is not None:
                self.prompt_progress = chunk["prompt_progress"]
                self.status = "reading"
                ev["prompt_progress"] = self.prompt_progress
                ev["status"] = self.status

            if chunk.get("usage") is not None:
                self.usage = chunk["usage"]
                ev["usage"] = self.usage
            if chunk.get("timings") is not None:
                self.timings = chunk["timings"]
                ev["timings"] = self.timings
            if chunk.get("strata_mcp") is not None:
                self._on_tool_locked(chunk["strata_mcp"])
                ev["strata_mcp"] = chunk["strata_mcp"]

            choices = chunk.get("choices") or []
            choice0 = choices[0] if choices else {}
            delta = choice0.get("delta") or {}
            if choice0.get("finish_reason") is not None:
                self.finish_reason = choice0.get("finish_reason")
                ev["finish_reason"] = self.finish_reason

            last_tool = self.tools[-1] if self.tools else None
            rc = delta.get("reasoning_content")
            if rc:
                if self.first_token_at is None:
                    self.first_token_at = now
                    self._first_perf = perf
                if self._think_start_perf is None:
                    self._think_start_perf = perf
                if self.status in ("queued", "loading", "reading"):
                    self.status = "generating"
                if last_tool and self.reasoning and last_tool.get("rat") == len(self.reasoning):
                    rc = "\n\n" + rc
                self.reasoning += rc
                self.delta_chunks += 1
                ev["reasoning_content"] = rc
                ev["status"] = self.status

            ct = delta.get("content")
            if ct:
                if self.first_token_at is None:
                    self.first_token_at = now
                    self._first_perf = perf
                if self._think_start_perf is not None and self.think_secs is None:
                    self.think_secs = round(perf - self._think_start_perf, 3)
                    ev["think_secs"] = self.think_secs
                if self.status in ("queued", "loading", "reading"):
                    self.status = "generating"
                if last_tool and self.content and last_tool.get("at") == len(self.content):
                    ct = "\n\n" + ct
                self.content += ct
                self.delta_chunks += 1
                ev["content"] = ct
                ev["status"] = self.status

            if delta.get("tool_calls") is not None:
                ev["tool_calls"] = delta["tool_calls"]

            if ev:
                ev.setdefault("type", "chunk")
                ev["delta_chunks"] = self.delta_chunks
                self._emit_locked(ev)

    def _finalize_tools_locked(self) -> None:
        for t in self.tools:
            if t.get("state") in ("writing", "running"):
                t["state"] = "skipped"
                t["ms"] = None

    def finish_ok(self, cancelled: bool = False) -> None:
        with self.cond:
            if self.is_terminal():
                return
            perf = time.perf_counter()
            if self._think_start_perf is not None and self.think_secs is None:
                self.think_secs = round(perf - self._think_start_perf, 3)
            self._finalize_tools_locked()
            self.finished_at = time.time()
            self.status = "stopped" if cancelled else "completed"
            self._emit_locked(
                {
                    "type": "done",
                    "status": self.status,
                    "interrupted": self.interrupted,
                    "think_secs": self.think_secs,
                    "usage": self.usage,
                    "timings": self.timings,
                    "finish_reason": self.finish_reason,
                }
            )

    def finish_error(self, message: str) -> None:
        with self.cond:
            if self.is_terminal():
                return
            perf = time.perf_counter()
            if self._think_start_perf is not None and self.think_secs is None:
                self.think_secs = round(perf - self._think_start_perf, 3)
            self._finalize_tools_locked()
            self.finished_at = time.time()
            self.error = str(message or "Unknown inference error")
            self.status = "error"
            self._emit_locked(
                {
                    "type": "error",
                    "status": "error",
                    "error": self.error,
                    "think_secs": self.think_secs,
                    "usage": self.usage,
                    "timings": self.timings,
                }
            )

    def _tok_s_locked(self) -> float | None:
        if isinstance(self.timings, dict) and self.timings.get("predicted_per_second"):
            try:
                return round(float(self.timings["predicted_per_second"]), 1)
            except (TypeError, ValueError):
                pass
        n = (self.usage or {}).get("completion_tokens") if isinstance(self.usage, dict) else None
        if n and self.first_token_at:
            end = self.finished_at or time.time()
            secs = end - self.first_token_at
            if secs > 0.2:
                return round(float(n) / secs, 1)
        if self.delta_chunks >= 2 and self.first_token_at:
            end = self.finished_at or time.time()
            secs = end - self.first_token_at
            if secs > 0.3:
                return round(self.delta_chunks / secs, 1)
        return None

    def _summary_locked(self) -> dict[str, Any]:
        end = self.finished_at or time.time()
        elapsed = round(max(0.0, end - (self.started_at or self.created_at)), 2)
        return {
            "id": self.id,
            "chat_id": self.chat_id,
            "client_msg_id": self.client_msg_id,
            "title": self.title,
            "model": self.model,
            "status": self.status,
            "active": self.is_active(),
            "created_at": self.created_at,
            "started_at": self.started_at,
            "first_token_at": self.first_token_at,
            "finished_at": self.finished_at,
            "updated_at": self.updated_at,
            "elapsed_s": elapsed,
            "prompt_progress": self.prompt_progress,
            "content_len": len(self.content),
            "reasoning_len": len(self.reasoning),
            "delta_chunks": self.delta_chunks,
            "tool_count": len(self.tools),
            "tok_s": self._tok_s_locked(),
            "think_secs": self.think_secs,
            "usage": self.usage,
            "timings": self.timings,
            "finish_reason": self.finish_reason,
            "error": self.error,
            "interrupted": self.interrupted,
            "from_thinking": self.from_thinking,
            "projection": self.projection,
            "seq": self.seq,
        }

    def summary(self) -> dict[str, Any]:
        with self.lock:
            return self._summary_locked()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            out = self._summary_locked()
            out.update(
                {
                    "prompt_preview": self.prompt_preview,
                    "content": self.content,
                    "reasoning": self.reasoning,
                    "tools": [dict(t) for t in self.tools],
                    "limit": self.limit,
                }
            )
            return out

    def to_persist_dict(self) -> dict[str, Any]:
        return self.snapshot()

    def wait_events(
        self, after_seq: int = 0, timeout: float = 15.0, *, need_initial: bool = False
    ) -> tuple[bool, list[dict[str, Any]], bool]:
        """Return (needs_snapshot, events, is_terminal).

        When need_initial is True (fresh SSE attach) or the bounded ring
        evicted events after after_seq, returns needs_snapshot=True so the
        caller emits a full state snapshot first without spinning when seq==0.
        """
        with self.cond:
            if need_initial:
                return True, [], self.is_terminal()
            if after_seq < self.seq:
                oldest = self.events[0][0] if self.events else (self.seq + 1)
                if after_seq < oldest - 1:
                    return True, [], self.is_terminal()
            if self.seq <= after_seq and not self.is_terminal():
                self.cond.wait(timeout=timeout)
            if after_seq < self.seq:
                oldest = self.events[0][0] if self.events else (self.seq + 1)
                if after_seq < oldest - 1:
                    return True, [], self.is_terminal()
            evs = [ev for s, ev in self.events if s > after_seq]
            return False, evs, self.is_terminal()


class BackgroundJobManager:
    """In-memory registry + atomic JSON persistence for background inference jobs."""

    def __init__(
        self,
        state_dir: Path | None = None,
        max_jobs: int = 50,
        on_finish: Callable[[BackgroundJob], None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, BackgroundJob] = {}
        self.max_jobs = max(5, int(max_jobs))
        self.on_finish = on_finish
        self.jobs_dir: Path | None = (Path(state_dir) / "jobs") if state_dir is not None else None
        if self.jobs_dir is not None:
            self._load_disk()

    def configure_dir(self, state_dir: Path | None) -> None:
        with self._lock:
            self.jobs_dir = (Path(state_dir) / "jobs") if state_dir is not None else None
        if self.jobs_dir is not None:
            self._load_disk()

    def _load_disk(self) -> None:
        if self.jobs_dir is None:
            return
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        loaded: list[BackgroundJob] = []
        for path in sorted(self.jobs_dir.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    continue
                job = BackgroundJob.from_dict(raw)
                if job.is_active():
                    job.status = "error"
                    job.finished_at = time.time()
                    job.error = "Server restarted while inference was in progress"
                    self._write_job_file(job)
                loaded.append(job)
            except Exception:
                continue
        with self._lock:
            for job in loaded:
                self._jobs.setdefault(job.id, job)
            self._trim_locked()

    def _write_job_file(self, job: BackgroundJob) -> None:
        if self.jobs_dir is None or not is_valid_job_id(job.id):
            return
        try:
            self.jobs_dir.mkdir(parents=True, exist_ok=True)
            dest = self.jobs_dir / f"{job.id}.json"
            tmp = self.jobs_dir / f".{job.id}.tmp"
            tmp.write_text(json.dumps(job.to_persist_dict(), ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, dest)
        except OSError:
            pass

    def _remove_job_file(self, job_id: str) -> None:
        if self.jobs_dir is None or not is_valid_job_id(job_id):
            return
        try:
            (self.jobs_dir / f"{job_id}.json").unlink(missing_ok=True)
        except OSError:
            pass

    def _trim_locked(self) -> None:
        finished = sorted(
            (j for j in self._jobs.values() if j.is_terminal()),
            key=lambda j: (j.finished_at or j.updated_at or j.created_at),
            reverse=True,
        )
        for stale in finished[self.max_jobs :]:
            self._jobs.pop(stale.id, None)
            self._remove_job_file(stale.id)

    def create(
        self,
        *,
        chat_id: str = "",
        client_msg_id: str = "",
        title: str = "",
        prompt_preview: str = "",
        model: str = "",
        from_thinking: bool = False,
        projection: bool | None = None,
    ) -> BackgroundJob:
        job = BackgroundJob(
            chat_id=chat_id,
            client_msg_id=client_msg_id,
            title=title,
            prompt_preview=prompt_preview,
            model=model,
            from_thinking=from_thinking,
            projection=projection,
        )
        with self._lock:
            self._jobs[job.id] = job
            self._trim_locked()
        self._write_job_file(job)
        return job

    def persist(self, job: BackgroundJob, *, force: bool = False) -> None:
        if self.jobs_dir is None:
            return
        now = time.monotonic()
        if not force and (now - job._persist_last_ts) < 2.0:
            return
        job._persist_last_ts = now
        self._write_job_file(job)

    def notify_finished(self, job: BackgroundJob) -> None:
        self.persist(job, force=True)
        cb = self.on_finish
        if cb is not None:
            try:
                cb(job)
            except Exception:
                pass

    def get(self, job_id: str) -> BackgroundJob | None:
        if not is_valid_job_id(job_id):
            return None
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self, chat_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            jobs = list(self._jobs.values())
        if chat_id:
            jobs = [j for j in jobs if j.chat_id == chat_id]
        jobs.sort(key=lambda j: (j.is_active(), j.created_at), reverse=True)
        return [j.summary() for j in jobs]

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values() if j.is_active())

    def cancel(self, job_id: str, *, interrupted: bool = False) -> BackgroundJob | None:
        job = self.get(job_id)
        if job is None:
            return None
        with job.lock:
            if interrupted:
                job.interrupted = True
            job.cancel_event.set()
        return job

    def delete(self, job_id: str) -> tuple[bool, str]:
        if not is_valid_job_id(job_id):
            return False, "not_found"
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False, "not_found"
            if job.is_active():
                return False, "active"
            self._jobs.pop(job_id, None)
        self._remove_job_file(job_id)
        return True, "deleted"

    def cancel_all(self) -> int:
        with self._lock:
            active = [j for j in self._jobs.values() if j.is_active()]
        for job in active:
            job.cancel_event.set()
        return len(active)
