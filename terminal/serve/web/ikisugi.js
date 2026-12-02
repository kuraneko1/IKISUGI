// serve/web/ikisugi.js - Obsidian Minimalist PWA, Server-Side Background Inference,
// Live Jobs Monitor, and Interactive SVG Telemetry Curve for IKISUGI.
"use strict";

window.IkisugiApp = (function () {
  const $id = (id) => document.getElementById(id);

  // ------------------------------------------------------------------ utilities
  function escHtml(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, (c) => (
      {"&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;"}[c]
    ));
  }

  function fmtNum(n, d = 0) {
    if (n == null || Number.isNaN(Number(n))) return "–";
    return Number(n).toLocaleString(undefined, {maximumFractionDigits: d, minimumFractionDigits: d});
  }

  function fmtElapsed(secs) {
    if (secs == null || Number.isNaN(Number(secs))) return "–";
    const s = Math.max(0, Number(secs));
    if (s < 60) return `${s.toFixed(1)}s`;
    const m = Math.floor(s / 60);
    const rem = Math.round(s % 60);
    return `${m}m ${String(rem).padStart(2, "0")}s`;
  }

  function fmtClock(tsSec) {
    if (!tsSec) return "–";
    return new Date(tsSec * 1000).toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  }

  function authHeaders(json = false) {
    if (typeof headers === "function") return headers(json);
    const h = {};
    if (json) h["Content-Type"] = "application/json";
    return h;
  }

  function b64uToUint8(b64u) {
    const pad = "=".repeat((4 - (b64u.length % 4)) % 4);
    const raw = atob((b64u + pad).replace(/-/g, "+").replace(/_/g, "/"));
    const out = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) out[i] = raw.charCodeAt(i);
    return out;
  }

  function isActiveStatus(st) {
    return st === "queued" || st === "loading" || st === "reading" || st === "generating";
  }

  function statusBadgeTone(st) {
    if (st === "generating" || st === "completed") return "generating";
    if (st === "reading" || st === "loading") return "reading";
    if (st === "queued" || st === "stopped") return "queued";
    if (st === "error") return "error";
    return "idle";
  }

  function statusLabel(st, snap) {
    if (st === "queued") return "Queued";
    if (st === "loading") return "Loading model";
    if (st === "reading") {
      const pp = snap && snap.prompt_progress;
      if (pp && pp.total > 0) {
        const pct = Math.min(100, Math.round((100 * (pp.processed || 0)) / pp.total));
        return `Reading prompt · ${pct}%`;
      }
      return "Reading prompt";
    }
    if (st === "generating") {
      return snap && snap.tok_s ? `Generating · ${fmtNum(snap.tok_s, 1)} tok/s` : "Generating";
    }
    if (st === "completed") return "Completed";
    if (st === "stopped") return snap && snap.interrupted ? "Interrupted" : "Stopped";
    if (st === "error") return "Error";
    return st || "Unknown";
  }

  function sleepMs(ms, signal) {
    return new Promise((resolve) => {
      if (signal && signal.aborted) { resolve(); return; }
      const t = setTimeout(() => {
        if (signal) signal.removeEventListener("abort", onAbort);
        resolve();
      }, ms);
      function onAbort() {
        clearTimeout(t);
        resolve();
      }
      if (signal) signal.addEventListener("abort", onAbort, {once: true});
    });
  }

  // ------------------------------------------------------------------ state
  let swReg = null;
  let vapidKey = "";
  let pushSupported = false;
  let pushPrefs = {job_done: true, job_error: true};
  let jobsCache = [];
  let jobsFilter = "all";
  let selectedJobId = "";
  let jobsPollTimer = null;
  let detailAbort = null;
  let detailJobId = "";
  let reconcileInFlight = null;

  // Chart state
  let chartMetric = "tok_s";
  let chartEma = 5;
  let lastHistory = null;
  let lastHistoryTime = 0;

  // ------------------------------------------------------------------ message hydration & meta
  function applySnapshotToMessage(m, snap) {
    if (!m || !snap) return;
    m.jobId = snap.id;
    m.text = snap.content || "";
    m.reasoning = snap.reasoning || "";
    if (snap.think_secs != null) m.thinkSecs = snap.think_secs;
    if (Array.isArray(snap.tools)) m.tools = snap.tools.map((t) => ({...t}));
    if (snap.limit != null) m.limit = snap.limit;
    if (snap.from_thinking) m.fromThinking = true;
    delete m.stopped;
    delete m.interrupted;
    delete m.error;
    if (snap.status === "stopped") {
      m.stopped = true;
      if (snap.interrupted) m.interrupted = true;
    } else if (snap.status === "error") {
      m.error = snap.error || "Unknown inference error";
    }
    if (!isActiveStatus(snap.status)) {
      m.meta = buildMeta(m, snap, null);
    }
  }

  function buildMeta(m, snap, localFirstAt) {
    const usage = snap && snap.usage;
    const timings = snap && snap.timings;
    const n = usage && usage.completion_tokens != null
      ? usage.completion_tokens
      : (timings && timings.predicted_n != null ? timings.predicted_n : null);
    let tokRate = snap && snap.tok_s != null ? Number(snap.tok_s) : null;
    if (tokRate == null && timings && timings.predicted_per_second) {
      tokRate = Number(timings.predicted_per_second);
    }
    if (tokRate == null && n && localFirstAt) {
      const secs = (performance.now() - localFirstAt) / 1000;
      if (secs > 0.25) tokRate = n / secs;
    }
    const cut = !!(m.interrupted || (snap && snap.interrupted));
    const ended = cut ? tr("chat.interruptedLower", "interrupted") : tr("chat.stoppedLower", "stopped");
    let meta = "";
    if (n) {
      meta = tr("chat.tokens", {one: "{n} token", other: "{n} tokens"}, {n: fmtNum(n), count: n});
      if (tokRate != null && tokRate > 0) meta += ` · ${fmtNum(tokRate, 1)} tok/s`;
      if (m.stopped) meta += ` · ${ended}`;
      if (typeof projectionLoaded === "function" && projectionLoaded()) {
        meta += settings && settings.esp
          ? ` · ${tr("chat.projectionOn", "projection on")}`
          : ` · ${tr("chat.projectionOff", "projection off")}`;
      }
    } else if (m.stopped) {
      meta = cut ? tr("chat.interrupted", "Interrupted") : tr("chat.stopped", "Stopped");
    }
    const ran = (m.tools || []).filter((t) => t.state === "done" || t.state === "error").length;
    if (ran) {
      meta = `${meta ? `${meta} · ` : ""}${tr("chat.toolCalls", {one: "{n} tool call", other: "{n} tool calls"}, {n: ran})}`;
    }
    if (m.limit) {
      meta = `${meta ? `${meta} · ` : ""}${tr("chat.toolLimit", "stopped at the limit of {n} tool rounds (mcp.max_rounds)", {n: m.limit})}`;
    }
    if (m.fromThinking) {
      meta = `${meta ? `${meta} · ` : ""}${tr("chat.fromStoppedThinking", "answer from the stopped thinking")}`;
    }
    return meta;
  }

  function applySseEventToMessage(m, ev, state) {
    if (!ev || !ev.type) return;
    if (ev.type === "snapshot" && ev.job) {
      const job = ev.job;
      m.text = job.content || "";
      m.reasoning = job.reasoning || "";
      if (job.think_secs != null) m.thinkSecs = job.think_secs;
      if (Array.isArray(job.tools)) m.tools = job.tools.map((t) => ({...t}));
      if (job.limit != null) m.limit = job.limit;
      if (job.usage) state.usage = job.usage;
      if (job.timings) state.timings = job.timings;
      state.status = job.status || state.status;
      state.promptProgress = job.prompt_progress || state.promptProgress;
      state.snap = Object.assign({}, state.snap, job);
      if (job.status === "stopped") {
        m.stopped = true;
        if (job.interrupted) m.interrupted = true;
      } else if (job.status === "error") {
        m.error = job.error || "Unknown inference error";
      }
      return;
    }
    if (ev.type === "status") {
      state.status = ev.status || state.status;
      state.snap.status = state.status;
      return;
    }
    if (ev.type === "chunk") {
      if (ev.status) {
        state.status = ev.status;
        state.snap.status = ev.status;
      }
      if (ev.prompt_progress) {
        state.promptProgress = ev.prompt_progress;
        state.snap.prompt_progress = ev.prompt_progress;
      }
      if (ev.usage) { state.usage = ev.usage; state.snap.usage = ev.usage; }
      if (ev.timings) {
        state.timings = ev.timings;
        state.snap.timings = ev.timings;
        if (ev.timings.predicted_per_second) state.snap.tok_s = Number(ev.timings.predicted_per_second);
      }
      if (ev.think_secs != null) {
        m.thinkSecs = ev.think_secs;
        state.snap.think_secs = ev.think_secs;
      }
      if (ev.strata_mcp && typeof onTool === "function") {
        onTool(m, ev.strata_mcp);
      }
      if (ev.reasoning_content) {
        if (!state.firstAt) state.firstAt = performance.now();
        m.reasoning += ev.reasoning_content;
      }
      if (ev.content) {
        if (!state.firstAt) state.firstAt = performance.now();
        m.text += ev.content;
      }
      return;
    }
    if (ev.type === "done") {
      state.status = ev.status || "completed";
      state.snap.status = state.status;
      if (ev.usage) { state.usage = ev.usage; state.snap.usage = ev.usage; }
      if (ev.timings) {
        state.timings = ev.timings;
        state.snap.timings = ev.timings;
        if (ev.timings.predicted_per_second) state.snap.tok_s = Number(ev.timings.predicted_per_second);
      }
      if (ev.think_secs != null) m.thinkSecs = ev.think_secs;
      if (state.status === "stopped") m.stopped = true;
      if (ev.interrupted) { m.interrupted = true; state.snap.interrupted = true; }
      state.terminal = true;
      return;
    }
    if (ev.type === "error") {
      state.status = "error";
      state.snap.status = "error";
      if (ev.usage) { state.usage = ev.usage; state.snap.usage = ev.usage; }
      if (ev.timings) { state.timings = ev.timings; state.snap.timings = ev.timings; }
      if (ev.think_secs != null) m.thinkSecs = ev.think_secs;
      m.error = ev.error || "Unknown inference error";
      state.terminal = true;
    }
  }

  // ------------------------------------------------------------------ active chat bar
  function updateBgBar(active, snap, noteText) {
    const bar = $id("bg-job-bar");
    if (!bar) return;
    if (!active) {
      bar.hidden = true;
      return;
    }
    bar.hidden = false;
    const st = (snap && snap.status) || "queued";
    const dot = $id("bg-job-dot");
    if (dot) {
      dot.className = `ik-dot ${st === "generating" ? "generating" : st === "reading" ? "reading" : st === "queued" || st === "loading" ? "queued" : "idle"}`;
    }
    const statusEl = $id("bg-job-status");
    if (statusEl) statusEl.textContent = noteText || statusLabel(st, snap);
    const metaEl = $id("bg-job-meta");
    if (metaEl) {
      const tok = snap && snap.usage && snap.usage.completion_tokens;
      const chunks = snap && snap.delta_chunks;
      const parts = ["Safe to close browser or lock screen — running on server"];
      if (tok) parts.unshift(`${fmtNum(tok)} tok`);
      else if (chunks) parts.unshift(`${fmtNum(chunks)} chunks`);
      metaEl.textContent = parts.join(" · ");
    }
    const fill = $id("bg-job-fill");
    const prog = $id("bg-job-prog");
    if (fill && prog) {
      if (st === "reading" && snap && snap.prompt_progress && snap.prompt_progress.total > 0) {
        const pct = Math.min(100, Math.round((100 * (snap.prompt_progress.processed || 0)) / snap.prompt_progress.total));
        prog.dataset.tone = "info";
        fill.style.width = `${pct}%`;
      } else if (st === "generating") {
        delete prog.dataset.tone;
        fill.style.width = "100%";
      } else {
        delete prog.dataset.tone;
        fill.style.width = "22%";
      }
    }
  }

  // ------------------------------------------------------------------ background job streaming
  async function streamBackgroundJob(snapOrId, msg, el, opts = {}) {
    const jobId = typeof snapOrId === "string" ? snapOrId : snapOrId.id;
    const initSnap = typeof snapOrId === "object" && snapOrId ? snapOrId : {id: jobId, status: "queued"};
    const sseController = new AbortController();
    const state = {
      jobId,
      lastSeq: 0,
      status: initSnap.status || "queued",
      promptProgress: initSnap.prompt_progress || null,
      usage: initSnap.usage || null,
      timings: initSnap.timings || null,
      snap: {...initSnap},
      firstAt: null,
      terminal: false,
      userStopped: false,
    };

    const stopFn = async (interrupted) => {
      if (!busy || busy.jobId !== jobId) return;
      state.userStopped = true;
      busy.cutAfterTool = false;
      if (interrupted) busy.cut = true;
      updateBgBar(true, state.snap, interrupted ? "Interrupting job…" : "Stopping job…");
      try {
        await fetch(`api/jobs/${encodeURIComponent(jobId)}/cancel`, {
          method: "POST",
          headers: authHeaders(true),
          body: JSON.stringify({interrupted: !!interrupted}),
        });
      } catch (e) { /* network hiccup during cancel */ }
      setTimeout(() => {
        if (busy && busy.jobId === jobId && !state.terminal) sseController.abort();
      }, 2500);
    };

    busy = {
      controller: {
        abort() { stopFn(!!(busy && busy.cut)); },
        get signal() { return sseController.signal; },
      },
      msg,
      jobId,
      cut: false,
      cutAfterTool: false,
      stop: stopFn,
    };
    setBusy(true);
    paintLive();
    updateBgBar(true, state.snap);

    let frame = 0;
    const findMsgEl = () => {
      if (el && el.isConnected) return el;
      const idx = messages.indexOf(msg);
      if (idx >= 0) {
        const list = $id("chat") && $id("chat").querySelectorAll(".st-msg");
        if (list && list[idx]) return list[idx];
      }
      return $id("chat") && $id("chat").lastElementChild;
    };
    const paint = () => {
      frame = 0;
      const target = findMsgEl();
      if (target) updateAssistant(target, msg, true);
      updateBgBar(true, state.snap);
      scrollDown();
    };

    let attempt = 0;
    while (!state.terminal && !sseController.signal.aborted) {
      let sawDoneLine = false;
      try {
        const url = `api/jobs/${encodeURIComponent(jobId)}/stream?after=${state.lastSeq}`;
        const r = await fetch(url, {headers: authHeaders(), signal: sseController.signal});
        if (r.status === 404) {
          throw new Error("Background job is no longer on the server.");
        }
        if (r.status === 401) {
          throw new Error(tr("toast.keyNeeded", "This server needs an API key: add it under About > Settings."));
        }
        if (!r.ok) {
          let errMsg = `HTTP ${r.status}`;
          try { errMsg = (await r.json()).error.message || errMsg; } catch (e) { /* ignore */ }
          throw new Error(errMsg);
        }
        attempt = 0;
        const reader = r.body.getReader();
        const dec = new TextDecoder();
        let buf = "";
        for (;;) {
          const {value, done} = await reader.read();
          if (done) break;
          buf += dec.decode(value, {stream: true});
          let nl;
          while ((nl = buf.indexOf("\n")) >= 0) {
            const line = buf.slice(0, nl).trim();
            buf = buf.slice(nl + 1);
            if (!line.startsWith("data:")) continue;
            const data = line.slice(5).trim();
            if (data === "[DONE]") { sawDoneLine = true; continue; }
            let ev;
            try { ev = JSON.parse(data); } catch (e) { continue; }
            if (ev.seq) state.lastSeq = Math.max(state.lastSeq, Number(ev.seq));
            applySseEventToMessage(msg, ev, state);
            if (busy && busy.cutAfterTool && !busy.cut && !(msg.tools || []).some((t) => t.state === "running")) {
              busy.cut = true;
              stopFn(true);
            }
            if (!frame) frame = requestAnimationFrame(paint);
            if (state.terminal) break;
          }
          if (state.terminal) break;
        }
      } catch (e) {
        if (sseController.signal.aborted || state.userStopped) {
          msg.stopped = true;
          break;
        }
        if (String(e.message || "").includes("no longer on the server") || String(e.message || "").includes("API key")) {
          msg.error = e.message;
          toast("error", tr("toast.requestFailed", "The request failed"), msg.error, 6000);
          break;
        }
      }

      if (state.terminal || state.userStopped || sseController.signal.aborted) break;

      // Transient network drop / iOS sleep: check job status directly, else reconnect seamlessly.
      attempt += 1;
      if (attempt > 30) {
        msg.error = "Lost connection to background job after repeated retries.";
        break;
      }
      updateBgBar(true, state.snap, sawDoneLine ? "Syncing background job…" : "Reconnecting to background job…");
      try {
        const sr = await fetch(`api/jobs/${encodeURIComponent(jobId)}`, {headers: authHeaders(), signal: sseController.signal});
        if (sr.ok) {
          const sj = (await sr.json()).job;
          if (sj && !isActiveStatus(sj.status)) {
            applySnapshotToMessage(msg, sj);
            state.snap = sj;
            state.terminal = true;
            break;
          }
        } else if (sr.status === 404) {
          msg.error = "Background job expired from server.";
          break;
        }
      } catch (e) { /* still offline, wait & retry */ }
      await sleepMs(Math.min(3000, 700 * attempt), sseController.signal);
    }

    const cut = !!(busy && busy.cut) || !!msg.interrupted;
    if (cut) msg.interrupted = true;
    for (const t of msg.tools || []) {
      if (t.state === "writing" || t.state === "running") { t.state = "skipped"; t.ms = null; }
    }
    if (!msg.meta && (!isActiveStatus(state.status) || msg.stopped || msg.error)) {
      msg.meta = buildMeta(msg, state.snap, state.firstAt);
    }

    updateBgBar(false);
    busy = null;
    setBusy(false);
    paintLive();
    if (frame) cancelAnimationFrame(frame);
    const finalEl = findMsgEl();
    if (finalEl) updateAssistant(finalEl, msg, false);
    saveChat();
    scrollDown();
    settlePending(cut, !msg.stopped && !msg.error);
    refreshJobs({quiet: true});
  }

  async function runBackgroundJob({body, msg, el, finishing, chatId: reqChatId}) {
    const lastUser = [...messages].reverse().find((x) => x.role === "user");
    const titleHint = (typeof chat === "object" && chat && chat.title)
      ? chat.title
      : ((lastUser && lastUser.text) || "").split("\n")[0].trim().slice(0, 80);

    const payload = {
      ...body,
      ikisugi_chat_id: reqChatId || "",
      ikisugi_title: titleHint,
      ikisugi_from_thinking: !!finishing,
    };

    try {
      const r = await fetch("api/jobs", {
        method: "POST",
        headers: authHeaders(true),
        body: JSON.stringify(payload),
      });
      if (!r.ok) {
        let errMsg = `HTTP ${r.status}`;
        try { errMsg = (await r.json()).error.message || errMsg; } catch (e) { /* not json */ }
        if (r.status === 401) errMsg = tr("toast.keyNeeded", "This server needs an API key: add it under About > Settings.");
        throw new Error(errMsg);
      }
      const data = await r.json();
      const job = data.job;
      msg.jobId = job.id;
      saveChat(); // persist jobId before streaming so closing immediately preserves it
      refreshJobs({quiet: true});
      await streamBackgroundJob(job, msg, el, {finishing});
    } catch (e) {
      msg.error = e.message || String(e);
      toast("error", tr("toast.requestFailed", "The request failed"), msg.error, 6000);
      updateBgBar(false);
      busy = null;
      setBusy(false);
      paintLive();
      updateAssistant(el, msg, false);
      saveChat();
      scrollDown();
      settlePending(false, false);
    }
  }

  // ------------------------------------------------------------------ reconciliation & resume
  async function reconcileActiveJobs() {
    if (reconcileInFlight) return reconcileInFlight;
    reconcileInFlight = (async () => {
      try {
        await refreshJobs({quiet: true});
        if (!Array.isArray(messages)) return;
        const jobMap = new Map(jobsCache.map((j) => [j.id, j]));
        let changed = false;
        let activeAttach = null;

        for (let i = 0; i < messages.length; i++) {
          const m = messages[i];
          if (!m || m.role !== "assistant" || !m.jobId) continue;
          const isUnfinishedLocal = !m.meta && !m.error && !m.stopped;
          const known = jobMap.get(m.jobId);
          const shouldSync = isUnfinishedLocal || (known && !isActiveStatus(known.status) && m.text === "" && !m.reasoning);
          if (!shouldSync) continue;

          try {
            const r = await fetch(`api/jobs/${encodeURIComponent(m.jobId)}`, {headers: authHeaders()});
            if (!r.ok) continue;
            const snap = (await r.json()).job;
            if (!snap) continue;
            if (isActiveStatus(snap.status)) {
              applySnapshotToMessage(m, snap);
              if (!busy && (!activeAttach || i === messages.length - 1)) {
                activeAttach = {snap, msg: m, index: i};
              }
              changed = true;
            } else {
              applySnapshotToMessage(m, snap);
              changed = true;
            }
          } catch (e) { /* ignore transient error */ }
        }

        if (changed) {
          saveChat();
          renderChat();
        }
        if (activeAttach && !busy) {
          const list = $id("chat") && $id("chat").querySelectorAll(".st-msg");
          const el = (list && list[activeAttach.index]) || ($id("chat") && $id("chat").lastElementChild);
          if (el) {
            streamBackgroundJob(activeAttach.snap, activeAttach.msg, el, {});
          }
        }
      } finally {
        reconcileInFlight = null;
      }
    })();
    return reconcileInFlight;
  }

  async function openJobInChat(jobId) {
    if (!jobId) return;
    if (busy && busy.jobId === jobId) {
      showTab("chat");
      return;
    }

    // Check current open chat first
    const curIdx = Array.isArray(messages) ? messages.findIndex((m) => m && m.jobId === jobId) : -1;
    if (curIdx >= 0) {
      showTab("chat");
      await reconcileActiveJobs();
      return;
    }

    // Check other saved chats if IndexedDB list is enabled
    if (typeof listOn !== "undefined" && listOn && Array.isArray(chats)) {
      const targetChat = chats.find((c) => Array.isArray(c.messages) && c.messages.some((m) => m && m.jobId === jobId));
      if (targetChat) {
        if (busy) {
          toast("warn", "Reply streaming", "Stop the active chat stream before switching chats.");
          return;
        }
        if (typeof openChat === "function") openChat(targetChat.id);
        showTab("chat");
        await reconcileActiveJobs();
        return;
      }
    }

    if (busy) {
      toast("warn", "Reply streaming", "Stop the active chat stream before opening another job in Chat.");
      return;
    }

    // Job originated elsewhere (e.g. another browser/device): import into Chat
    try {
      const r = await fetch(`api/jobs/${encodeURIComponent(jobId)}`, {headers: authHeaders()});
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const snap = (await r.json()).job;
      if (!snap) return;

      const userMsg = {
        role: "user",
        text: snap.prompt_preview || snap.title || "(Background inference job)",
        images: [],
        files: [],
        time: Math.round((snap.created_at || Date.now() / 1000) * 1000),
      };
      const asstMsg = {
        role: "assistant",
        text: snap.content || "",
        reasoning: snap.reasoning || "",
        time: Math.round((snap.started_at || snap.created_at || Date.now() / 1000) * 1000),
        jobId: snap.id,
      };
      applySnapshotToMessage(asstMsg, snap);

      if (typeof listOn !== "undefined" && listOn && typeof H !== "undefined" && typeof showChat === "function") {
        const nc = H.newChat();
        nc.title = snap.title || "";
        nc.messages = [userMsg, asstMsg];
        chats.push(nc);
        showChat(nc);
      } else {
        if (messages.length > 0 && typeof setMessages === "function") {
          setMessages([...messages, userMsg, asstMsg]);
        } else {
          messages.push(userMsg, asstMsg);
        }
        renderChat();
        saveChat();
      }
      showTab("chat");
      if (isActiveStatus(snap.status)) {
        const el = $id("chat") && $id("chat").lastElementChild;
        if (el) streamBackgroundJob(snap, asstMsg, el, {});
      }
    } catch (e) {
      toast("error", "Could not open job", e.message || String(e), 4000);
    }
  }

  // ------------------------------------------------------------------ Jobs Tab & Inspector
  function updateJobBadges(jobs) {
    const active = jobs.filter((j) => isActiveStatus(j.status)).length;
    const done = jobs.filter((j) => j.status === "completed").length;
    const elAct = $id("jobs-stat-active");
    const elDone = $id("jobs-stat-done");
    const elTot = $id("jobs-stat-total");
    if (elAct) elAct.textContent = String(active);
    if (elDone) elDone.textContent = String(done);
    if (elTot) elTot.textContent = String(jobs.length);

    for (const bid of ["jobs-badge", "mjobs-badge"]) {
      const b = $id(bid);
      if (!b) continue;
      b.hidden = active === 0;
      b.textContent = String(active);
    }
  }

  function renderJobsList() {
    const box = $id("jobs-list");
    if (!box) return;
    let items = jobsCache;
    if (jobsFilter === "active") items = jobsCache.filter((j) => isActiveStatus(j.status));
    else if (jobsFilter === "completed") items = jobsCache.filter((j) => j.status === "completed" || j.status === "stopped");
    else if (jobsFilter === "error") items = jobsCache.filter((j) => j.status === "error");

    if (!items.length) {
      box.innerHTML = `<div class="st-card"><span class="muted small">${
        jobsCache.length ? "No jobs match this filter." : "No background jobs yet. Send a message in Chat to start one."
      }</span></div>`;
      return;
    }

    box.innerHTML = items.map((j) => {
      const tone = statusBadgeTone(j.status);
      const sel = j.id === selectedJobId ? " selected" : "";
      const tok = j.usage && j.usage.completion_tokens ? `${fmtNum(j.usage.completion_tokens)} tok` : `${fmtNum(j.content_len || 0)} ch`;
      const speed = j.tok_s ? ` · ${fmtNum(j.tok_s, 1)} t/s` : "";
      return `<button type="button" class="job-card${sel}" data-job-id="${escHtml(j.id)}">
        <div class="job-card__top">
          <span class="job-card__title">${escHtml(j.title || j.id)}</span>
          <span class="st-badge st-badge--${tone} on">${escHtml(statusLabel(j.status, j))}</span>
        </div>
        <div class="job-card__meta">
          <span>${escHtml(fmtClock(j.created_at))} · ${escHtml(fmtElapsed(j.elapsed_s))}</span>
          <span>${escHtml(tok + speed)}</span>
        </div>
      </button>`;
    }).join("");
  }

  function renderJobDetailSnapshot(snap) {
    const emptyEl = $id("job-detail-empty");
    const detailEl = $id("job-detail");
    if (!detailEl || !emptyEl) return;
    if (!snap) {
      emptyEl.hidden = false;
      detailEl.hidden = true;
      return;
    }
    emptyEl.hidden = true;
    detailEl.hidden = false;

    const active = isActiveStatus(snap.status);
    $id("jd-title").textContent = snap.title || snap.id;
    $id("jd-sub").textContent = `${snap.id} · ${snap.model || "model"} · Created ${fmtClock(snap.created_at)}`;
    $id("jd-status").textContent = statusLabel(snap.status, snap);
    $id("jd-tps").textContent = snap.tok_s != null ? `${fmtNum(snap.tok_s, 1)} t/s` : "–";
    const ctok = snap.usage && snap.usage.completion_tokens;
    $id("jd-tokens").textContent = ctok != null ? fmtNum(ctok) : (snap.content_len ? `${fmtNum(snap.content_len)} ch` : "–");
    $id("jd-elapsed").textContent = fmtElapsed(snap.elapsed_s);

    const stopBtn = $id("jd-stop");
    const delBtn = $id("jd-delete");
    if (stopBtn) stopBtn.hidden = !active;
    if (delBtn) delBtn.hidden = active;

    const prog = $id("jd-prog");
    const fill = $id("jd-fill");
    if (prog && fill) {
      prog.hidden = !active;
      if (snap.status === "reading" && snap.prompt_progress && snap.prompt_progress.total > 0) {
        const pct = Math.min(100, Math.round((100 * (snap.prompt_progress.processed || 0)) / snap.prompt_progress.total));
        prog.dataset.tone = "info";
        fill.style.width = `${pct}%`;
      } else if (snap.status === "generating") {
        delete prog.dataset.tone;
        fill.style.width = "100%";
      } else {
        delete prog.dataset.tone;
        fill.style.width = "20%";
      }
    }

    const errBox = $id("jd-error-box");
    if (errBox) {
      errBox.hidden = !snap.error;
      errBox.textContent = snap.error || "";
    }

    const promptWrap = $id("jd-prompt-wrap");
    const promptEl = $id("jd-prompt");
    if (promptWrap && promptEl) {
      promptWrap.hidden = !snap.prompt_preview;
      promptEl.textContent = snap.prompt_preview || "";
    }

    const thinkWrap = $id("jd-think-wrap");
    const thinkEl = $id("jd-think");
    if (thinkWrap && thinkEl) {
      thinkWrap.hidden = !snap.reasoning;
      thinkEl.textContent = snap.reasoning || "";
    }

    const outEl = $id("jd-output");
    if (outEl) {
      outEl.textContent = snap.content || (active ? "(streaming on server…)" : "(no output)");
    }
  }

  function stopDetailStream() {
    if (detailAbort) {
      detailAbort.abort();
      detailAbort = null;
    }
    detailJobId = "";
  }

  async function selectJob(jobId) {
    selectedJobId = jobId || "";
    renderJobsList();
    if (!selectedJobId) {
      stopDetailStream();
      renderJobDetailSnapshot(null);
      return;
    }
    if (detailJobId !== selectedJobId) stopDetailStream();

    try {
      const r = await fetch(`api/jobs/${encodeURIComponent(selectedJobId)}`, {headers: authHeaders()});
      if (!r.ok) {
        if (r.status === 404) {
          selectedJobId = "";
          renderJobDetailSnapshot(null);
          refreshJobs({quiet: true});
        }
        return;
      }
      const snap = (await r.json()).job;
      renderJobDetailSnapshot(snap);
      if (snap && isActiveStatus(snap.status) && detailJobId !== snap.id) {
        watchJobInDetail(snap);
      }
    } catch (e) { /* ignore */ }
  }

  async function watchJobInDetail(initialSnap) {
    stopDetailStream();
    const jid = initialSnap.id;
    detailJobId = jid;
    const ac = new AbortController();
    detailAbort = ac;
    const dummyMsg = {text: initialSnap.content || "", reasoning: initialSnap.reasoning || "", tools: initialSnap.tools || []};
    const state = {
      status: initialSnap.status || "queued",
      promptProgress: initialSnap.prompt_progress || null,
      usage: initialSnap.usage || null,
      timings: initialSnap.timings || null,
      snap: {...initialSnap},
      firstAt: null,
      terminal: false,
    };
    let lastSeq = 0;

    try {
      const r = await fetch(`api/jobs/${encodeURIComponent(jid)}/stream?after=${lastSeq}`, {
        headers: authHeaders(),
        signal: ac.signal,
      });
      if (!r.ok || !r.body) return;
      const reader = r.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const {value, done} = await reader.read();
        if (done) break;
        buf += dec.decode(value, {stream: true});
        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line.startsWith("data:")) continue;
          const data = line.slice(5).trim();
          if (data === "[DONE]") continue;
          let ev;
          try { ev = JSON.parse(data); } catch (e) { continue; }
          if (ev.seq) lastSeq = Math.max(lastSeq, Number(ev.seq));
          applySseEventToMessage(dummyMsg, ev, state);
          if (selectedJobId === jid) {
            renderJobDetailSnapshot({
              ...state.snap,
              content: dummyMsg.text,
              reasoning: dummyMsg.reasoning,
              content_len: dummyMsg.text.length,
              error: dummyMsg.error || state.snap.error,
              interrupted: dummyMsg.interrupted || state.snap.interrupted,
            });
          }
          if (state.terminal) {
            refreshJobs({quiet: true});
            return;
          }
        }
      }
    } catch (e) { /* aborted or network drop */ }
  }

  async function refreshJobs(opts = {}) {
    try {
      const r = await fetch("api/jobs", {headers: authHeaders()});
      if (!r.ok) return;
      const data = await r.json();
      jobsCache = Array.isArray(data.jobs) ? data.jobs : [];
      updateJobBadges(jobsCache);
      renderJobsList();
      if (selectedJobId && !jobsCache.some((j) => j.id === selectedJobId)) {
        selectedJobId = jobsCache[0] ? jobsCache[0].id : "";
      } else if (!selectedJobId && jobsCache.length && tab === "jobs") {
        selectedJobId = jobsCache[0].id;
      }
      if (tab === "jobs" && selectedJobId && (!detailAbort || detailJobId !== selectedJobId)) {
        const local = jobsCache.find((j) => j.id === selectedJobId);
        if (local) {
          const sr = await fetch(`api/jobs/${encodeURIComponent(selectedJobId)}`, {headers: authHeaders()});
          if (sr.ok) {
            const snap = (await sr.json()).job;
            renderJobDetailSnapshot(snap);
            if (snap && isActiveStatus(snap.status)) watchJobInDetail(snap);
          }
        }
      } else if (tab === "jobs" && !selectedJobId) {
        renderJobDetailSnapshot(null);
      }
    } catch (e) {
      if (!opts.quiet) toast("warn", "Jobs refresh failed", e.message || String(e), 3000);
    }
  }

  // ------------------------------------------------------------------ Obsidian Interactive SVG Telemetry Curve
  const CHART_SPECS = {
    tok_s: {label: "Decode tok/s", unit: "t/s", dec: 1, color: "#34d399", scale: 1},
    prefill_tok_s_mean: {label: "Prefill tok/s", unit: "t/s", dec: 0, color: "#38bdf8", scale: 1},
    gpu_util: {label: "GPU Load", unit: "%", dec: 0, color: "#a78bfa", scale: 1},
    gpu_mem_used: {label: "VRAM Used", unit: "GB", dec: 2, color: "#34d399", scale: 1 / 1024},
    gpu_temp: {label: "GPU Temp", unit: "°C", dec: 0, color: "#fbbf24", scale: 1},
    gpu_power: {label: "GPU Power", unit: "W", dec: 0, color: "#f87171", scale: 1},
  };

  function calcEma(arr, span) {
    if (!span || span <= 1 || arr.length === 0) return arr.slice();
    const k = 2 / (span + 1);
    const out = [arr[0]];
    for (let i = 1; i < arr.length; i++) {
      out.push(arr[i] * k + out[i - 1] * (1 - k));
    }
    return out;
  }

  function renderTelemetryChart() {
    const svg = $id("ikTelemetryChart");
    const tip = $id("ikTelemetryTip");
    const statsEl = $id("ik-chart-stats");
    const rangeEl = $id("ik-chart-range");
    if (!svg || !lastHistory) return;

    const spec = CHART_SPECS[chartMetric] || CHART_SPECS.tok_s;
    const rawArr = Array.isArray(lastHistory[chartMetric]) ? lastHistory[chartMetric] : [];
    const pts = [];
    const endTs = lastHistoryTime || (Date.now() / 1000);
    for (let i = 0; i < rawArr.length; i++) {
      const v = rawArr[i];
      if (v == null || Number.isNaN(Number(v))) continue;
      const val = Number(v) * spec.scale;
      const ts = endTs - (rawArr.length - 1 - i);
      pts.push({i, ts, raw: val});
    }

    if (pts.length < 2) {
      svg.innerHTML = `<text x="410" y="110" text-anchor="middle" fill="var(--st-ink-muted)" font-size="13">Collecting ${escHtml(spec.label)} samples...</text>`;
      if (statsEl) statsEl.textContent = `${spec.label}: waiting for samples`;
      if (rangeEl) rangeEl.textContent = "–";
      if (tip) tip.style.display = "none";
      return;
    }

    const emaVals = calcEma(pts.map((p) => p.raw), chartEma);
    for (let i = 0; i < pts.length; i++) pts[i].ema = emaVals[i];

    const W = 820, H = 215;
    const padL = 48, padR = 16, padT = 16, padB = 26;
    const pw = W - padL - padR, ph = H - padT - padB;

    let minV = Infinity, maxV = -Infinity, sumV = 0;
    for (const p of pts) {
      if (p.raw < minV) minV = p.raw;
      if (p.raw > maxV) maxV = p.raw;
      sumV += p.raw;
    }
    const meanV = sumV / pts.length;
    const latest = pts[pts.length - 1];
    let yLo = chartMetric === "gpu_util" ? 0 : Math.min(minV, 0);
    let yHi = maxV <= yLo ? yLo + 10 : maxV * 1.12;
    if (chartMetric === "gpu_util" && yHi < 100) yHi = 100;
    const spanY = yHi - yLo || 1;

    const xAt = (idx) => padL + (idx / (pts.length - 1)) * pw;
    const yAt = (v) => padT + ph - ((v - yLo) / spanY) * ph;

    let grid = "";
    for (let g = 0; g <= 4; g++) {
      const y = padT + (ph * g) / 4;
      const v = yHi - (spanY * g) / 4;
      grid += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--st-line-soft)" stroke-dasharray="3 4"/>`;
      grid += `<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="var(--st-ink-muted)" font-size="10.5">${escHtml(fmtNum(v, spec.dec))}</text>`;
    }

    const rawPath = pts.map((p, idx) => `${idx ? "L" : "M"}${xAt(idx).toFixed(1)},${yAt(p.raw).toFixed(1)}`).join("");
    const emaPath = pts.map((p, idx) => `${idx ? "L" : "M"}${xAt(idx).toFixed(1)},${yAt(p.ema).toFixed(1)}`).join("");
    const areaPath = `${emaPath} L${xAt(pts.length - 1).toFixed(1)},${(padT + ph).toFixed(1)} L${padL},${(padT + ph).toFixed(1)} Z`;

    const startLbl = fmtClock(pts[0].ts);
    const endLbl = fmtClock(latest.ts);
    const col = spec.color;

    svg.innerHTML = `
      <defs>
        <linearGradient id="ikAreaGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="${col}" stop-opacity="0.28"/>
          <stop offset="100%" stop-color="${col}" stop-opacity="0.01"/>
        </linearGradient>
      </defs>
      ${grid}
      <path d="${areaPath}" fill="url(#ikAreaGrad)"/>
      ${chartEma > 0 ? `<path d="${rawPath}" fill="none" stroke="${col}" stroke-opacity="0.26" stroke-width="1.3"/>` : ""}
      <path d="${emaPath}" fill="none" stroke="${col}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
      <text x="${padL}" y="${H - 6}" fill="var(--st-ink-muted)" font-size="10.5">${escHtml(startLbl)}</text>
      <text x="${W - padR}" y="${H - 6}" text-anchor="end" fill="var(--st-ink-muted)" font-size="10.5">${escHtml(endLbl)}</text>
      <line id="ikCrossLine" x1="0" y1="${padT}" x2="0" y2="${padT + ph}" stroke="var(--st-ink-muted)" stroke-width="1" stroke-dasharray="3 3" visibility="hidden"/>
      <circle id="ikCrossDot" cx="0" cy="0" r="4.2" fill="${col}" stroke="var(--st-bg)" stroke-width="1.8" visibility="hidden"/>
      <rect id="ikChartHit" x="${padL}" y="${padT}" width="${pw}" height="${ph}" fill="transparent" style="cursor:crosshair"/>
    `;

    if (rangeEl) rangeEl.textContent = `${pts.length}s window · ${startLbl} – ${endLbl}`;
    if (statsEl) {
      statsEl.textContent = `${spec.label}: Latest ${fmtNum(latest.raw, spec.dec)} ${spec.unit} · Avg ${fmtNum(meanV, spec.dec)} ${spec.unit} · Peak ${fmtNum(maxV, spec.dec)} ${spec.unit} · Min ${fmtNum(minV, spec.dec)} ${spec.unit}`;
    }

    const hit = $id("ikChartHit");
    const cLine = $id("ikCrossLine");
    const cDot = $id("ikCrossDot");
    if (!hit || !cLine || !cDot || !tip) return;

    const showAt = (clientX) => {
      const rect = svg.getBoundingClientRect();
      if (!rect.width) return;
      const sx = ((clientX - rect.left) / rect.width) * W;
      const ratio = Math.max(0, Math.min(1, (sx - padL) / pw));
      const idx = Math.round(ratio * (pts.length - 1));
      const p = pts[idx];
      const px = xAt(idx);
      const py = yAt(chartEma > 0 ? p.ema : p.raw);
      cLine.setAttribute("x1", px.toFixed(1));
      cLine.setAttribute("x2", px.toFixed(1));
      cLine.setAttribute("visibility", "visible");
      cDot.setAttribute("cx", px.toFixed(1));
      cDot.setAttribute("cy", py.toFixed(1));
      cDot.setAttribute("visibility", "visible");

      tip.innerHTML = `<strong>${escHtml(fmtClock(p.ts))}</strong><br>${escHtml(spec.label)}: ${escHtml(fmtNum(p.raw, spec.dec))} ${escHtml(spec.unit)}${
        chartEma > 0 ? `<br>EMA ${chartEma}: ${escHtml(fmtNum(p.ema, spec.dec))} ${escHtml(spec.unit)}` : ""
      }`;
      tip.style.display = "block";
      const leftPx = Math.min(rect.width - tip.offsetWidth - 8, Math.max(8, (px / W) * rect.width - tip.offsetWidth / 2));
      const topPx = Math.max(4, (py / H) * rect.height - tip.offsetHeight - 10);
      tip.style.left = `${leftPx}px`;
      tip.style.top = `${topPx}px`;
    };
    const hideCross = () => {
      cLine.setAttribute("visibility", "hidden");
      cDot.setAttribute("visibility", "hidden");
      tip.style.display = "none";
    };

    hit.onmousemove = (e) => showAt(e.clientX);
    hit.ontouchmove = (e) => { if (e.touches && e.touches[0]) showAt(e.touches[0].clientX); };
    hit.onmouseleave = hideCross;
    hit.ontouchend = hideCross;
  }

  // ------------------------------------------------------------------ PWA & Push Diagnostics
  function setPushMsg(text, isErr = false) {
    const el = $id("pushMsg");
    if (!el) return;
    el.textContent = text || "";
    el.classList.toggle("err", !!isErr);
  }

  function applyPushPrefsUi() {
    const jd = $id("pref-job-done");
    const je = $id("pref-job-error");
    if (jd) jd.setAttribute("aria-checked", String(!!pushPrefs.job_done));
    if (je) je.setAttribute("aria-checked", String(!!pushPrefs.job_error));
  }

  async function updatePwaDiagnostics() {
    const httpsEl = $id("chkHttps");
    const standEl = $id("chkStandalone");
    const swEl = $id("chkSw");
    const permEl = $id("chkPerm");
    const subEl = $id("subCount");
    const guide = $id("iosInstallGuide");

    const secure = location.protocol === "https:" || location.hostname === "localhost" || location.hostname === "127.0.0.1";
    const standalone = !!(matchMedia("(display-mode: standalone)").matches || navigator.standalone === true);
    const isIos = /iphone|ipad|ipod/i.test(navigator.userAgent || "");

    if (guide) guide.style.display = isIos && !standalone ? "block" : "none";
    if (httpsEl) {
      httpsEl.textContent = secure ? `OK (${location.protocol.replace(":", "")})` : "HTTP (LAN/Tailscale OK for bg jobs; HTTPS needed for Push)";
      httpsEl.className = secure ? "ik-st-ok" : "ik-st-ng";
    }
    if (standEl) {
      standEl.textContent = standalone ? "Installed PWA" : "Browser tab";
      standEl.className = standalone ? "ik-st-ok" : "muted";
    }
    if (swEl) {
      swEl.textContent = swReg ? "Active" : ("serviceWorker" in navigator ? "Pending / HTTP" : "Unsupported");
      swEl.className = swReg ? "ik-st-ok" : "ik-st-ng";
    }

    try {
      const r = await fetch("api/push/vapid-key", {headers: authHeaders()});
      if (r.ok) {
        const d = await r.json();
        pushSupported = !!d.supported;
        vapidKey = d.public_key || "";
        if (d.prefs) pushPrefs = {...pushPrefs, ...d.prefs};
        applyPushPrefsUi();
        if (subEl) subEl.textContent = `Registered devices: ${d.subscribers || 0}`;
      }
    } catch (e) { /* ignore */ }

    const enableBtn = $id("push-enable-btn");
    const testBtn = $id("push-test-btn");
    if (permEl) {
      if (!pushSupported) {
        permEl.textContent = "Server missing python-cryptography";
        permEl.className = "ik-st-ng";
      } else if (!("Notification" in window) || !("PushManager" in window)) {
        permEl.textContent = "Browser unsupported";
        permEl.className = "ik-st-ng";
      } else {
        const p = Notification.permission;
        permEl.textContent = p === "granted" ? "Granted" : p === "denied" ? "Denied" : "Not enabled";
        permEl.className = p === "granted" ? "ik-st-ok" : "ik-st-ng";
      }
    }
    if (enableBtn) enableBtn.disabled = !pushSupported || !secure || !("Notification" in window);
    if (testBtn) testBtn.disabled = !pushSupported;
  }

  async function enableWebPush() {
    try {
      if (!pushSupported || !vapidKey) {
        setPushMsg("Web Push requires python-cryptography on the server.", true);
        return;
      }
      if (!swReg && "serviceWorker" in navigator) {
        swReg = await navigator.serviceWorker.register("/sw.js", {scope: "/", updateViaCache: "none"});
      }
      if (!swReg) throw new Error("Service Worker not available (requires HTTPS or localhost)");
      const perm = await Notification.requestPermission();
      if (perm !== "granted") {
        setPushMsg(`Notification permission: ${perm}`, true);
        await updatePwaDiagnostics();
        return;
      }
      const sub = await swReg.pushManager.subscribe({
        userVisibleOnly: true,
        applicationServerKey: b64uToUint8(vapidKey),
      });
      const r = await fetch("api/push/subscribe", {
        method: "POST",
        headers: authHeaders(true),
        body: JSON.stringify(sub.toJSON()),
      });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      setPushMsg("Push notifications enabled for this device.", false);
      await updatePwaDiagnostics();
    } catch (e) {
      setPushMsg(e.message || String(e), true);
    }
  }

  async function sendTestPush() {
    try {
      const r = await fetch("api/push/test", {
        method: "POST",
        headers: authHeaders(true),
        body: "{}",
      });
      const d = await r.json();
      if (d.sent > 0) setPushMsg(`Sent test notification to ${d.sent} device(s).`, false);
      else setPushMsg(d.message || "No notifications delivered (enable notifications first).", true);
    } catch (e) {
      setPushMsg(e.message || String(e), true);
    }
  }

  async function clearPushDevices() {
    try {
      const r = await fetch("api/push/clear-all", {
        method: "POST",
        headers: authHeaders(true),
        body: "{}",
      });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      setPushMsg("Cleared saved push subscriptions.", false);
      await updatePwaDiagnostics();
    } catch (e) {
      setPushMsg(e.message || String(e), true);
    }
  }

  async function togglePushPref(key) {
    pushPrefs[key] = !pushPrefs[key];
    applyPushPrefsUi();
    try {
      await fetch("api/push/prefs", {
        method: "POST",
        headers: authHeaders(true),
        body: JSON.stringify(pushPrefs),
      });
    } catch (e) { /* ignore */ }
  }

  // ------------------------------------------------------------------ wiring & hooks
  function wireUi() {
    // Mobile bottom tabbar
    for (const btn of document.querySelectorAll(".ik-nav-btn[data-mtab]")) {
      btn.onclick = () => showTab(btn.dataset.mtab);
    }

    // Chat bg bar buttons
    const viewBtn = $id("bg-job-view-btn");
    if (viewBtn) {
      viewBtn.onclick = () => {
        if (busy && busy.jobId) selectedJobId = busy.jobId;
        showTab("jobs");
      };
    }
    const barStopBtn = $id("bg-job-stop-btn");
    if (barStopBtn) {
      barStopBtn.onclick = () => {
        if (busy && busy.stop) busy.stop(false);
      };
    }

    // Jobs filter pills
    const filterBox = $id("jobs-filter-pills");
    if (filterBox) {
      filterBox.addEventListener("click", (e) => {
        const pill = e.target.closest("[data-jfilter]");
        if (!pill) return;
        jobsFilter = pill.dataset.jfilter;
        for (const p of filterBox.querySelectorAll(".dom-pill")) {
          p.classList.toggle("active", p === pill);
        }
        renderJobsList();
      });
    }

    const jobsRefreshBtn = $id("jobs-refresh-btn");
    if (jobsRefreshBtn) jobsRefreshBtn.onclick = () => refreshJobs();

    const jobsList = $id("jobs-list");
    if (jobsList) {
      jobsList.addEventListener("click", (e) => {
        const card = e.target.closest(".job-card[data-job-id]");
        if (card) selectJob(card.dataset.jobId);
      });
    }

    const jdOpenChat = $id("jd-open-chat");
    if (jdOpenChat) jdOpenChat.onclick = () => { if (selectedJobId) openJobInChat(selectedJobId); };

    const jdStop = $id("jd-stop");
    if (jdStop) {
      jdStop.onclick = async () => {
        if (!selectedJobId) return;
        try {
          await fetch(`api/jobs/${encodeURIComponent(selectedJobId)}/cancel`, {
            method: "POST",
            headers: authHeaders(true),
            body: JSON.stringify({interrupted: false}),
          });
          await refreshJobs({quiet: true});
          await selectJob(selectedJobId);
        } catch (e) {
          toast("error", "Stop failed", e.message || String(e), 4000);
        }
      };
    }

    const jdDelete = $id("jd-delete");
    if (jdDelete) {
      jdDelete.onclick = async () => {
        if (!selectedJobId) return;
        try {
          const r = await fetch(`api/jobs/${encodeURIComponent(selectedJobId)}/delete`, {
            method: "POST",
            headers: authHeaders(true),
            body: "{}",
          });
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          stopDetailStream();
          selectedJobId = "";
          await refreshJobs({quiet: true});
        } catch (e) {
          toast("error", "Delete failed", e.message || String(e), 4000);
        }
      };
    }

    // Telemetry metric & EMA pills
    const metricPills = $id("ik-chart-metric-pills");
    if (metricPills) {
      metricPills.addEventListener("click", (e) => {
        const pill = e.target.closest("[data-cmetric]");
        if (!pill) return;
        chartMetric = pill.dataset.cmetric;
        for (const p of metricPills.querySelectorAll(".dom-pill")) p.classList.toggle("active", p === pill);
        renderTelemetryChart();
      });
    }
    const emaPills = $id("ik-chart-ema-pills");
    if (emaPills) {
      emaPills.addEventListener("click", (e) => {
        const pill = e.target.closest("[data-cema]");
        if (!pill) return;
        chartEma = Number(pill.dataset.cema) || 0;
        for (const p of emaPills.querySelectorAll(".dom-pill")) p.classList.toggle("active", p === pill);
        renderTelemetryChart();
      });
    }

    // Push diagnostics
    const enableBtn = $id("push-enable-btn");
    if (enableBtn) enableBtn.onclick = enableWebPush;
    const testBtn = $id("push-test-btn");
    if (testBtn) testBtn.onclick = sendTestPush;
    const clearBtn = $id("push-clear-btn");
    if (clearBtn) clearBtn.onclick = clearPushDevices;
    const prefDone = $id("pref-job-done");
    if (prefDone) prefDone.onclick = () => togglePushPref("job_done");
    const prefErr = $id("pref-job-error");
    if (prefErr) prefErr.onclick = () => togglePushPref("job_error");
  }

  function registerSw() {
    if (!("serviceWorker" in navigator)) return;
    navigator.serviceWorker.register("/sw.js", {scope: "/", updateViaCache: "none"})
      .then((reg) => {
        swReg = reg;
        if (tab === "about") updatePwaDiagnostics();
      })
      .catch(() => { /* HTTP non-localhost origins skip SW registration cleanly */ });

    navigator.serviceWorker.addEventListener("message", (event) => {
      const msg = event.data;
      if (msg && msg.type === "ikisugi-open-job" && msg.jobId) {
        openJobInChat(msg.jobId);
      }
    });
  }

  function onTab(activeTab) {
    if (activeTab === "jobs") {
      refreshJobs({quiet: true});
    } else {
      stopDetailStream();
    }
    if (activeTab === "monitor") {
      renderTelemetryChart();
    }
    if (activeTab === "about") {
      updatePwaDiagnostics();
    }
  }

  function onMetrics(m) {
    if (!m) return;
    if (typeof m.bg_jobs_active === "number") {
      for (const bid of ["jobs-badge", "mjobs-badge"]) {
        const b = $id(bid);
        if (!b) continue;
        b.hidden = m.bg_jobs_active <= 0;
        b.textContent = String(m.bg_jobs_active);
      }
    }
    if (m.history) {
      lastHistory = m.history;
      lastHistoryTime = m.time || (Date.now() / 1000);
      if (tab === "monitor") renderTelemetryChart();
    }
  }

  function boot() {
    wireUi();
    registerSw();
    updatePwaDiagnostics();

    // Check URL query (?job=<id>) after notification openWindow
    const qJob = new URLSearchParams(location.search).get("job");
    if (qJob) {
      try {
        const cleanUrl = location.pathname + (location.hash || "");
        history.replaceState(null, "", cleanUrl);
      } catch (e) { /* ignore */ }
    }

    // Reconcile immediately + shortly after start()'s IndexedDB openChats() settles
    reconcileActiveJobs().then(() => {
      if (qJob) openJobInChat(qJob);
    });
    setTimeout(reconcileActiveJobs, 250);

    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "visible") {
        reconcileActiveJobs();
      }
    });
    window.addEventListener("pageshow", () => {
      reconcileActiveJobs();
    });

    jobsPollTimer = setInterval(() => {
      if (tab === "jobs" || jobsCache.some((j) => isActiveStatus(j.status))) {
        refreshJobs({quiet: true});
      }
    }, 2500);
  }

  return {
    boot,
    onTab,
    onMetrics,
    runBackgroundJob,
    reconcileActiveJobs,
    openJobInChat,
    refreshJobs,
    renderTelemetryChart,
    updatePwaDiagnostics,
  };
})();

if (typeof document !== "undefined") {
  window.IkisugiApp.boot();
}
