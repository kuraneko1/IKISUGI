#!/usr/bin/env bash
set -euo pipefail

# IKISUGI Obsidian Minimalist PWA + Server-Side Background Inference Launcher
# Launches terminal/serve/server.py on an isolated port/GPU without touching
# any unrelated server instances (such as ~/Strata on port 8080).

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
TERM_DIR="${REPO_ROOT}/terminal"

CONFIG="${IKISUGI_CONFIG:-${HOME}/Strata/qsa27b-mla-262k-perf.json}"
HOST="${IKISUGI_HOST:-0.0.0.0}"
PORT="${IKISUGI_PORT:-8081}"
GPU="${IKISUGI_GPU:-0}"
PYTHON_BIN="${IKISUGI_PYTHON:-}"
STATE_DIR="${IKISUGI_STATE_DIR:-${HOME}/.cache/ikisugi-webui}"
NO_API_KEY=0
PUBLIC_TUNNEL=0
STOP_ONLY=0
EXTRA_ARGS=()

usage() {
  cat <<EOF
Usage: $(basename "$0") [options] [-- extra serve.server args]

Options:
  --config PATH       Strata/IKISUGI run config JSON (default: ${CONFIG})
  --port PORT         HTTP listen port (default: ${PORT})
  --gpu ID            CUDA_VISIBLE_DEVICES value (default: ${GPU})
  --host ADDR         Bind host (default: ${HOST})
  --python PATH       Python executable (default: ~/Strata/.venv/bin/python or python3)
  --state-dir PATH    Persistent jobs/WebPush directory (default: ${STATE_DIR})
  --no-api-key        Pass --no-api-key to serve.server
  --public            Also launch cloudflared quick tunnel if installed
  --stop              Stop the tracked IKISUGI server for --port and exit
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --state-dir) STATE_DIR="$2"; shift 2 ;;
    --no-api-key) NO_API_KEY=1; shift ;;
    --public) PUBLIC_TUNNEL=1; shift ;;
    --stop) STOP_ONLY=1; shift ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

mkdir -p "${STATE_DIR}"
PID_FILE="${STATE_DIR}/ikisugi-webui-${PORT}.pid"
LOG_FILE="${STATE_DIR}/ikisugi-webui-${PORT}.log"
TUNNEL_PID_FILE="${STATE_DIR}/ikisugi-tunnel-${PORT}.pid"
TUNNEL_LOG_FILE="${STATE_DIR}/ikisugi-tunnel-${PORT}.log"

stop_pidfile() {
  local pf="$1"
  local label="$2"
  if [[ -f "${pf}" ]]; then
    local old_pid
    old_pid="$(cat "${pf}" 2>/dev/null || true)"
    if [[ -n "${old_pid}" ]] && kill -0 "${old_pid}" 2>/dev/null; then
      echo "[ikisugi] Stopping existing ${label} (PID ${old_pid})..."
      kill -TERM "${old_pid}" 2>/dev/null || true
      for _ in $(seq 1 30); do
        if ! kill -0 "${old_pid}" 2>/dev/null; then
          break
        fi
        sleep 0.5
      done
      if kill -0 "${old_pid}" 2>/dev/null; then
        echo "[ikisugi] Force killing ${label} (PID ${old_pid})..."
        kill -KILL "${old_pid}" 2>/dev/null || true
      fi
    fi
    rm -f "${pf}"
  fi
}

stop_pidfile "${TUNNEL_PID_FILE}" "cloudflared tunnel"
stop_pidfile "${PID_FILE}" "IKISUGI server on port ${PORT}"

if [[ "${STOP_ONLY}" -eq 1 ]]; then
  exit 0
fi

if [[ -z "${PYTHON_BIN}" ]]; then
  if [[ -x "${HOME}/Strata/.venv/bin/python" ]]; then
    PYTHON_BIN="${HOME}/Strata/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  else
    echo "[ikisugi] Error: no python3 interpreter found" >&2
    exit 1
  fi
fi

if [[ ! -d "${TERM_DIR}/serve" ]]; then
  echo "[ikisugi] Error: ${TERM_DIR}/serve not found" >&2
  exit 1
fi

if [[ ! -f "${CONFIG}" ]]; then
  echo "[ikisugi] Error: config not found: ${CONFIG}" >&2
  exit 1
fi

if command -v ss >/dev/null 2>&1; then
  if ss -tln 2>/dev/null | grep -qE ":${PORT}[[:space:]]"; then
    echo "[ikisugi] Error: port ${PORT} is already in use by another process; refusing to steal it." >&2
    ss -tlnp 2>/dev/null | grep -E ":${PORT}[[:space:]]" >&2 || true
    exit 1
  fi
fi

CMD=("${PYTHON_BIN}" -m serve.server --engine strata --config "${CONFIG}" --host "${HOST}" --port "${PORT}")
if [[ "${NO_API_KEY}" -eq 1 ]]; then
  CMD+=(--no-api-key)
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

echo "[ikisugi] Starting IKISUGI PWA Server"
echo "  Repo     : ${REPO_ROOT}"
echo "  Python   : ${PYTHON_BIN}"
echo "  Config   : ${CONFIG}"
echo "  Bind     : ${HOST}:${PORT} (CUDA_VISIBLE_DEVICES=${GPU})"
echo "  StateDir : ${STATE_DIR}"
echo "  LogFile  : ${LOG_FILE}"

(
  cd "${TERM_DIR}"
  CUDA_VISIBLE_DEVICES="${GPU}" \
  IKISUGI_STATE_DIR="${STATE_DIR}" \
  setsid nohup "${CMD[@]}" > "${LOG_FILE}" 2>&1 < /dev/null &
  echo $! > "${PID_FILE}"
)

SRV_PID="$(cat "${PID_FILE}")"
HEALTH_URL="http://127.0.0.1:${PORT}/health"

READY=0
for _ in $(seq 1 120); do
  if ! kill -0 "${SRV_PID}" 2>/dev/null; then
    echo "[ikisugi] Server exited prematurely (PID ${SRV_PID}). Recent log:" >&2
    tail -n 40 "${LOG_FILE}" >&2 || true
    exit 1
  fi
  if curl -fsS -m 2 "${HEALTH_URL}" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 1
done

if [[ "${READY}" -ne 1 ]]; then
  echo "[ikisugi] Timed out waiting for ${HEALTH_URL}. Recent log:" >&2
  tail -n 40 "${LOG_FILE}" >&2 || true
  exit 1
fi

LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"
TS_IP=""
TS_DNS=""
TS_HTTPS=""
if command -v tailscale >/dev/null 2>&1; then
  TS_IP="$(tailscale ip -4 2>/dev/null | head -n1 || true)"
  TS_STATUS_JSON="$(tailscale status --json 2>/dev/null || true)"
  if [[ -n "${TS_STATUS_JSON}" ]]; then
    TS_DNS="$("${PYTHON_BIN}" -c 'import json,sys
try:
 d=json.load(sys.stdin)
 name=((d.get("Self") or {}).get("DNSName") or "").rstrip(".")
 print(name)
except Exception:
 pass' <<<"${TS_STATUS_JSON}" 2>/dev/null || true)"
  fi
  TS_SERVE="$(tailscale serve status 2>/dev/null || true)"
  if grep -qE "127\.0\.0\.1:${PORT}|localhost:${PORT}" <<<"${TS_SERVE}" 2>/dev/null; then
    TS_HTTPS="$(grep -oE 'https://[^[:space:]]+' <<<"${TS_SERVE}" | head -n1 || true)"
  fi
fi

PUBLIC_URL=""
if [[ "${PUBLIC_TUNNEL}" -eq 1 ]]; then
  if command -v cloudflared >/dev/null 2>&1; then
    setsid nohup cloudflared tunnel --url "http://127.0.0.1:${PORT}" > "${TUNNEL_LOG_FILE}" 2>&1 < /dev/null &
    echo $! > "${TUNNEL_PID_FILE}"
    for _ in $(seq 1 20); do
      PUBLIC_URL="$(grep -oE 'https://[a-zA-Z0-9.-]+\.trycloudflare\.com' "${TUNNEL_LOG_FILE}" 2>/dev/null | head -n1 || true)"
      if [[ -n "${PUBLIC_URL}" ]]; then
        break
      fi
      sleep 1
    done
  else
    echo "[ikisugi] Warning: --public requested, but cloudflared is not installed."
  fi
fi

echo ""
echo "[ikisugi] Live! (PID ${SRV_PID})"
echo "  Local           : http://127.0.0.1:${PORT}/"
if [[ -n "${LAN_IP}" ]]; then
  echo "  LAN             : http://${LAN_IP}:${PORT}/"
fi
if [[ -n "${TS_IP}" ]]; then
  echo "  Tailscale       : http://${TS_IP}:${PORT}/"
fi
if [[ -n "${TS_DNS}" ]]; then
  echo "  MagicDNS        : http://${TS_DNS}:${PORT}/"
fi
if [[ -n "${TS_HTTPS}" ]]; then
  echo "  Tailscale HTTPS : ${TS_HTTPS}"
elif [[ -n "${TS_DNS}" ]]; then
  echo "  PWA/Push tip    : Run 'tailscale serve --bg --https=8444 http://127.0.0.1:${PORT}' for HTTPS Push"
fi
if [[ -n "${PUBLIC_URL}" ]]; then
  echo "  Public Tunnel   : ${PUBLIC_URL}/"
fi
echo ""
