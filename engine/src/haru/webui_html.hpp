// src/haru/webui_html.hpp - Self-contained built-in WebUI for strata-haru (zero external deps, crackling-free video export).
#pragma once

namespace strata::haru {

inline constexpr const char* kWebUiHtml = R"HARU_HTML(<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Strata-Haru (C++/CUDA Standalone)</title>
<style>
  :root { --bg:#0d0f12; --card:#161a20; --line:#272d37; --ink:#edf1f7; --mut:#8b95a5; --acc:#4f9cf9; --ok:#3dd68c; --err:#f56565; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Hiragino Sans","Noto Sans JP",sans-serif; background:var(--bg); color:var(--ink); }
  .wrap { max-width:920px; margin:0 auto; padding:20px; }
  header { display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid var(--line); padding-bottom:12px; margin-bottom:16px; }
  h1 { margin:0; font-size:18px; font-weight:600; }
  .badge { font-size:12px; padding:4px 10px; border-radius:999px; background:#1e2530; color:var(--mut); }
  .badge.ok { color:var(--ok); }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  @media(max-width:740px){ .grid{ grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px; }
  label { display:block; font-size:12px; color:var(--mut); margin-bottom:6px; }
  textarea, input[type=number], input[type=text] { width:100%; background:#0f1318; color:var(--ink); border:1px solid var(--line); border-radius:8px; padding:8px 10px; font-size:13px; }
  textarea { min-height:110px; resize:vertical; font-family:inherit; }
  .row { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-top:10px; }
  button { background:var(--acc); color:#fff; border:none; border-radius:8px; padding:9px 16px; font-size:13px; font-weight:600; cursor:pointer; }
  button.sec { background:#252c37; color:var(--ink); }
  button.stop { background:var(--err); }
  button:disabled { opacity:.45; cursor:not-allowed; }
  canvas { width:100%; max-width:420px; aspect-ratio:1/1; border-radius:10px; border:1px solid var(--line); background:#11141a; display:block; margin:0 auto; }
  #transcript { height:180px; overflow-y:auto; background:#0f1318; border:1px solid var(--line); border-radius:8px; padding:10px; font-size:14px; line-height:1.6; white-space:pre-wrap; }
  .stats { font-size:12px; color:var(--mut); font-variant-numeric:tabular-nums; margin-top:8px; }
  a.dl { color:var(--ok); font-size:13px; text-decoration:none; padding:6px 10px; border:1px solid var(--ok); border-radius:8px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Strata-Haru Standalone (Zero-PyTorch C++/CUDA)</h1>
    <span id="status" class="badge">Connecting...</span>
  </header>

  <div class="grid">
    <div class="card">
      <label>System Prompt / Character Card</label>
      <textarea id="sysPrompt">ハルは明るく親しみやすい日本語の話し相手です。相づちを打ちながら自然に会話します。</textarea>
      <div class="row">
        <label style="margin:0;display:flex;align-items:center;gap:6px;color:var(--ink);">
          <input type="checkbox" id="speakFirst" checked> Speak first
        </label>
        <label style="margin:0;width:85px;">Temp <input type="number" id="temp" value="0.7" step="0.05"></label>
        <label style="margin:0;width:85px;">Guidance <input type="number" id="guidance" value="1.5" step="0.1"></label>
        <label style="margin:0;width:85px;">EOP Bias <input type="number" id="eopBias" value="0.0" step="0.2"></label>
      </div>
      <div class="row">
        <label style="margin:0;">Reference Voice (WAV/MP3/FLAC, 3s-180s):
          <input type="file" id="refFile" accept="audio/*" style="margin-top:4px;">
        </label>
        <span id="refStatus" class="stats">No reference loaded</span>
      </div>
      <div class="row">
        <button id="btnStart">Start Call</button>
        <button id="btnStop" class="stop" disabled>Stop Call</button>
      </div>
      <div id="downloads" class="row"></div>
    </div>

    <div class="card">
      <canvas id="viz" width="720" height="720"></canvas>
      <div id="stats" class="stats">Idle</div>
    </div>
  </div>

  <div class="card" style="margin-top:14px;">
    <label>Live Transcript</label>
    <div id="transcript"></div>
  </div>
</div>

<script>
const SR = 24000, FRAME = 3200;
let ws = null, ac = null, micStream = null, micNode = null, playNode = null;
let playQueue = [], playOffset = 0;
let recUserPcm = [], recModelPcm = [];
let videoDest = null, videoRec = null, videoChunks = [];
let userLvl = 0, modelLvl = 0, animId = 0, liveText = "";

const $ = id => document.getElementById(id);

async function checkStatus() {
  try {
    const r = await fetch("/api/status");
    const j = await r.json();
    $("status").textContent = `Ready | GPU ${j.device}` + (j.peer >= 0 ? ` + Peer ${j.peer}` : " (Single GPU)");
    $("status").classList.add("ok");
  } catch (e) {
    $("status").textContent = "Server unreachable";
  }
}
checkStatus();

function resampleLinear(src, srcSr, dstSr) {
  if (srcSr === dstSr) return src;
  const ratio = dstSr / srcSr;
  const out = new Float32Array(Math.round(src.length * ratio));
  for (let i = 0; i < out.length; i++) {
    const p = i / ratio, i0 = Math.min(src.length - 1, Math.floor(p)), i1 = Math.min(src.length - 1, i0 + 1);
    const f = p - i0;
    out[i] = src[i0] * (1 - f) + src[i1] * f;
  }
  return out;
}

$("refFile").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  $("refStatus").textContent = "Decoding...";
  const tmpAc = new AudioContext();
  const ab = await file.arrayBuffer();
  const decoded = await tmpAc.decodeAudioData(ab);
  await tmpAc.close();
  const mono = new Float32Array(decoded.length);
  for (let c = 0; c < decoded.numberOfChannels; c++) {
    const ch = decoded.getChannelData(c);
    for (let i = 0; i < mono.length; i++) mono[i] += ch[i] / decoded.numberOfChannels;
  }
  const pcm24 = resampleLinear(mono, decoded.sampleRate, SR);
  const res = await fetch("/api/reference", { method: "POST", body: pcm24.buffer });
  if (res.ok) {
    $("refStatus").textContent = `Uploaded ${(pcm24.length / SR).toFixed(1)}s @ 24kHz`;
  } else {
    $("refStatus").textContent = "Upload failed";
  }
});

function drawFrame() {
  const cv = $("viz"), ctx = cv.getContext("2d");
  ctx.fillStyle = "#11141a";
  ctx.fillRect(0, 0, cv.width, cv.height);
  ctx.fillStyle = "#edf1f7";
  ctx.font = "600 26px sans-serif";
  ctx.fillText("Strata-Haru Live", 32, 52);

  // User orb
  const ur = 46 + Math.min(60, userLvl * 260);
  ctx.beginPath(); ctx.arc(200, 260, ur, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(61,214,140,0.28)"; ctx.fill();
  ctx.strokeStyle = "#3dd68c"; ctx.lineWidth = 3; ctx.stroke();
  ctx.fillStyle = "#8b95a5"; ctx.font = "500 18px sans-serif";
  ctx.fillText("You", 184, 390);

  // Model orb
  const mr = 46 + Math.min(60, modelLvl * 260);
  ctx.beginPath(); ctx.arc(520, 260, mr, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(79,156,249,0.32)"; ctx.fill();
  ctx.strokeStyle = "#4f9cf9"; ctx.lineWidth = 3; ctx.stroke();
  ctx.fillStyle = "#8b95a5";
  ctx.fillText("Haru", 500, 390);

  // Recent transcript lines
  ctx.fillStyle = "#edf1f7"; ctx.font = "400 22px sans-serif";
  const tail = liveText.slice(-140);
  const lines = [];
  for (let i = 0; i < tail.length; i += 28) lines.push(tail.slice(i, i + 28));
  lines.slice(-6).forEach((ln, idx) => ctx.fillText(ln, 32, 470 + idx * 34));

  userLvl *= 0.88; modelLvl *= 0.88;
  animId = requestAnimationFrame(drawFrame);
}

function buildWavBlob(userChunks, modelChunks) {
  const uLen = userChunks.reduce((a, b) => a + b.length, 0);
  const mLen = modelChunks.reduce((a, b) => a + b.length, 0);
  const n = Math.max(uLen, mLen);
  const u = new Float32Array(n), m = new Float32Array(n);
  let off = 0; for (const c of userChunks) { u.set(c, off); off += c.length; }
  off = 0; for (const c of modelChunks) { m.set(c, off); off += c.length; }
  const buf = new ArrayBuffer(44 + n * 4);
  const dv = new DataView(buf);
  const ws = (o, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(o + i, s.charCodeAt(i)); };
  ws(0, "RIFF"); dv.setUint32(4, 36 + n * 4, true); ws(8, "WAVE");
  ws(12, "fmt "); dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 2, true);
  dv.setUint32(24, SR, true); dv.setUint32(28, SR * 4, true); dv.setUint16(32, 4, true); dv.setUint16(34, 16, true);
  ws(36, "data"); dv.setUint32(40, n * 4, true);
  let p = 44;
  for (let i = 0; i < n; i++) {
    // Centered mono-compatible stereo mix (both channels carry clean mixed dialogue)
    const mix = Math.max(-1, Math.min(1, (u[i] + m[i]) * 0.85));
    const s16 = Math.round(mix * 32767);
    dv.setInt16(p, s16, true); dv.setInt16(p + 2, s16, true); p += 4;
  }
  return new Blob([buf], { type: "audio/wav" });
}

async function startCall() {
  $("btnStart").disabled = true;
  $("btnStop").disabled = false;
  $("downloads").innerHTML = "";
  $("transcript").textContent = "";
  liveText = "";
  recUserPcm = []; recModelPcm = []; playQueue = []; playOffset = 0;

  ac = new AudioContext({ sampleRate: SR });
  // Dedicated audio destination ONLY for video MediaRecorder (prevents track contention / crackling)
  videoDest = ac.createMediaStreamDestination();
  const mixGain = ac.createGain();
  mixGain.gain.value = 0.85;
  mixGain.connect(videoDest);

  micStream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation:true, noiseSuppression:true, autoGainControl:true } });
  const micSrc = ac.createMediaStreamSource(micStream);
  micSrc.connect(mixGain);

  // Mic capture -> 24 kHz 3200-sample frames
  let micPending = new Float32Array(0);
  micNode = ac.createScriptProcessor(2048, 1, 1);
  micNode.onaudioprocess = (ev) => {
    const inp = ev.inputBuffer.getChannelData(0);
    let pk = 0; for (let i = 0; i < inp.length; i++) pk = Math.max(pk, Math.abs(inp[i]));
    userLvl = Math.max(userLvl, pk);
    const merged = new Float32Array(micPending.length + inp.length);
    merged.set(micPending, 0); merged.set(inp, micPending.length);
    let pos = 0;
    while (pos + FRAME <= merged.length) {
      const chunk = merged.slice(pos, pos + FRAME);
      recUserPcm.push(chunk);
      if (ws && ws.readyState === WebSocket.OPEN) {
        const pkt = new Uint8Array(1 + FRAME * 4);
        pkt[0] = 0x01;
        pkt.set(new Uint8Array(chunk.buffer), 1);
        ws.send(pkt);
      }
      pos += FRAME;
    }
    micPending = merged.slice(pos);
  };
  micSrc.connect(micNode);
  const zeroGain = ac.createGain(); zeroGain.gain.value = 0;
  micNode.connect(zeroGain); zeroGain.connect(ac.destination);

  // Playout node -> speakers + dedicated videoDest
  playNode = ac.createScriptProcessor(2048, 1, 1);
  playNode.onaudioprocess = (ev) => {
    const out = ev.outputBuffer.getChannelData(0);
    let w = 0;
    while (w < out.length) {
      if (playQueue.length === 0) { out.fill(0, w); break; }
      const cur = playQueue[0];
      const avail = cur.length - playOffset;
      const take = Math.min(avail, out.length - w);
      out.set(cur.subarray(playOffset, playOffset + take), w);
      playOffset += take; w += take;
      if (playOffset >= cur.length) { playQueue.shift(); playOffset = 0; }
    }
  };
  playNode.connect(ac.destination);
  playNode.connect(mixGain);

  // Start crackling-free video recorder (separate audio destination + 3.5 Mbps + 1000ms timeslice)
  drawFrame();
  const vStream = $("viz").captureStream(30);
  vStream.addTrack(videoDest.stream.getAudioTracks()[0]);
  const vMime = MediaRecorder.isTypeSupported("video/webm;codecs=vp8,opus") ? "video/webm;codecs=vp8,opus" : "video/webm";
  videoChunks = [];
  videoRec = new MediaRecorder(vStream, { mimeType: vMime, videoBitsPerSecond: 3500000, audioBitsPerSecond: 192000 });
  videoRec.ondataavailable = (e) => { if (e.data && e.data.size > 0) videoChunks.push(e.data); };
  videoRec.onstop = () => {
    const vBlob = new Blob(videoChunks, { type: vMime });
    const a = document.createElement("a");
    a.className = "dl"; a.href = URL.createObjectURL(vBlob); a.download = "haru_call.webm";
    a.textContent = "Download Video (.webm)";
    $("downloads").appendChild(a);
  };
  videoRec.start(1000);

  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${proto}//${location.host}/api/chat`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    ws.send(JSON.stringify({
      type: "start",
      system_prompt: $("sysPrompt").value,
      speak_first: $("speakFirst").checked,
      temperature: parseFloat($("temp").value) || 0.7,
      guidance_scale: parseFloat($("guidance").value) || 1.5,
      eop_bias: parseFloat($("eopBias").value) || 0.0
    }));
  };
  ws.onmessage = (ev) => {
    if (typeof ev.data === "string") {
      const msg = JSON.parse(ev.data);
      if (msg.type === "text") {
        if (msg.text) {
          liveText += msg.text;
          $("transcript").textContent = liveText;
          $("transcript").scrollTop = $("transcript").scrollHeight;
        }
        $("stats").textContent = `Frame #${msg.index} | ${msg.total_ms.toFixed(1)} ms (RTF ${(msg.total_ms/133.33).toFixed(2)}) | enc ${msg.enc_ms.toFixed(1)} / lm ${msg.lm_ms.toFixed(1)} / post ${msg.post_ms.toFixed(1)} / dec ${msg.dec_ms.toFixed(1)} ms`;
      } else if (msg.type === "error") {
        $("stats").textContent = "Error: " + msg.error;
      }
      return;
    }
    const bytes = new Uint8Array(ev.data);
    if (bytes.length > 1 && bytes[0] === 0x01) {
      const pcm = new Float32Array(ev.data.slice(1));
      let pk = 0; for (let i = 0; i < pcm.length; i++) pk = Math.max(pk, Math.abs(pcm[i]));
      modelLvl = Math.max(modelLvl, pk);
      playQueue.push(pcm);
      recModelPcm.push(pcm);
    }
  };
  ws.onclose = () => stopCall();
}

function stopCall() {
  if (ws) { try { ws.close(); } catch(_){} ws = null; }
  if (videoRec && videoRec.state !== "inactive") { try { videoRec.stop(); } catch(_){} }
  if (animId) { cancelAnimationFrame(animId); animId = 0; }
  if (micNode) { micNode.disconnect(); micNode = null; }
  if (playNode) { playNode.disconnect(); playNode = null; }
  if (micStream) { micStream.getTracks().forEach(t => t.stop()); micStream = null; }
  if (ac) { ac.close(); ac = null; }
  if (recModelPcm.length > 0 || recUserPcm.length > 0) {
    const wBlob = buildWavBlob(recUserPcm, recModelPcm);
    const a = document.createElement("a");
    a.className = "dl"; a.href = URL.createObjectURL(wBlob); a.download = "haru_call.wav";
    a.textContent = "Download Lossless WAV";
    $("downloads").appendChild(a);
  }
  $("btnStart").disabled = false;
  $("btnStop").disabled = true;
}

$("btnStart").addEventListener("click", startCall);
$("btnStop").addEventListener("click", stopCall);
</script>
</body>
</html>
)HARU_HTML";

}  // namespace strata::haru
