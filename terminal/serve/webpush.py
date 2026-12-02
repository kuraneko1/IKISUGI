"""Optional RFC 8291 (aes128gcm) + RFC 8292 (VAPID ES256) Web Push sender for IKISUGI PWA.

Adapted from qsa-dfly2/scripts/webpush.py. Uses stdlib + optional `cryptography`
so servers running in minimal Python environments without `cryptography` degrade
gracefully (push endpoints return `supported: false` without breaking startup).
"""
from __future__ import annotations

import base64
import json
import os
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

try:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    CRYPTO_AVAILABLE = True
except ImportError:
    CRYPTO_AVAILABLE = False

DEFAULT_PREFS = {
    "job_done": True,
    "job_error": True,
}


def b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64u_decode(text: str) -> bytes:
    pad = "=" * ((4 - len(text) % 4) % 4)
    return base64.urlsafe_b64decode(text + pad)


def _build_vapid_header(endpoint: str, vapid: dict[str, str]) -> str:
    parsed = urllib.parse.urlparse(endpoint)
    aud = f"{parsed.scheme}://{parsed.netloc}"
    header = b64u_encode(json.dumps({"typ": "JWT", "alg": "ES256"}, separators=(",", ":")).encode())
    payload = b64u_encode(
        json.dumps(
            {"aud": aud, "exp": int(time.time()) + 12 * 3600, "sub": vapid["subject"]},
            separators=(",", ":"),
        ).encode()
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    priv = serialization.load_pem_private_key(vapid["private_pem"].encode("ascii"), password=None)
    der_sig = priv.sign(signing_input, ec.ECDSA(hashes.SHA256()))
    r, s = decode_dss_signature(der_sig)
    raw_sig = r.to_bytes(32, "big") + s.to_bytes(32, "big")
    jwt_token = f"{header}.{payload}.{b64u_encode(raw_sig)}"
    return f"vapid t={jwt_token}, k={vapid['public_b64u']}"


def encrypt_aes128gcm(plaintext: bytes, p256dh_b64u: str, auth_b64u: str) -> bytes:
    """Encrypt push payload per RFC 8291 (aes128gcm)."""
    ua_pub_bytes = b64u_decode(p256dh_b64u)
    auth_secret = b64u_decode(auth_b64u)
    ua_pub = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), ua_pub_bytes)

    as_priv = ec.generate_private_key(ec.SECP256R1())
    as_pub_bytes = as_priv.public_key().public_bytes(
        serialization.Encoding.X962,
        serialization.PublicFormat.UncompressedPoint,
    )
    ecdh_secret = as_priv.exchange(ec.ECDH(), ua_pub)

    key_info = b"WebPush: info\x00" + ua_pub_bytes + as_pub_bytes
    ikm = HKDF(algorithm=hashes.SHA256(), length=32, salt=auth_secret, info=key_info).derive(ecdh_secret)

    salt = os.urandom(16)
    cek = HKDF(algorithm=hashes.SHA256(), length=16, salt=salt, info=b"Content-Encoding: aes128gcm\x00").derive(ikm)
    nonce = HKDF(algorithm=hashes.SHA256(), length=12, salt=salt, info=b"Content-Encoding: nonce\x00").derive(ikm)

    ciphertext = AESGCM(cek).encrypt(nonce, plaintext + b"\x02", None)
    header = salt + struct.pack("!I", 4096) + bytes([len(as_pub_bytes)]) + as_pub_bytes
    return header + ciphertext


def send_web_push(sub: dict[str, Any], payload: dict[str, Any], vapid: dict[str, str]) -> tuple[bool, int, str]:
    endpoint = sub["endpoint"]
    keys = sub["keys"]
    body = encrypt_aes128gcm(
        json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        keys["p256dh"],
        keys["auth"],
    )
    req = urllib.request.Request(
        endpoint,
        data=body,
        method="POST",
        headers={
            "Authorization": _build_vapid_header(endpoint, vapid),
            "Content-Encoding": "aes128gcm",
            "Content-Type": "application/octet-stream",
            "TTL": "86400",
            "Urgency": "high",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return True, resp.status, "OK"
    except urllib.error.HTTPError as e:
        err_text = e.read().decode("utf-8", errors="ignore")[:200]
        return False, e.code, err_text
    except Exception as e:
        return False, 0, str(e)


class WebPushStore:
    """Thread-safe VAPID keys, subscription store, and preference manager."""

    def __init__(self, state_dir: Path | None = None) -> None:
        self._lock = threading.Lock()
        self.state_dir: Path | None = Path(state_dir) if state_dir is not None else None
        self._mem_vapid: dict[str, str] | None = None
        self._mem_subs: list[dict[str, Any]] = []
        self._mem_prefs: dict[str, bool] = dict(DEFAULT_PREFS)

    def configure_dir(self, state_dir: Path | None) -> None:
        with self._lock:
            self.state_dir = Path(state_dir) if state_dir is not None else None

    def supported(self) -> bool:
        return CRYPTO_AVAILABLE

    def _path(self, name: str) -> Path | None:
        return (self.state_dir / name) if self.state_dir is not None else None

    def load_or_create_vapid(self) -> dict[str, str]:
        if not CRYPTO_AVAILABLE:
            return {"private_pem": "", "public_b64u": "", "subject": ""}
        with self._lock:
            vp = self._path("vapid.json")
            if vp is not None and vp.exists():
                try:
                    return json.loads(vp.read_text(encoding="utf-8"))
                except Exception:
                    pass
            if vp is None and self._mem_vapid is not None:
                return dict(self._mem_vapid)

            priv = ec.generate_private_key(ec.SECP256R1())
            priv_pem = priv.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            ).decode("ascii")
            pub_raw = priv.public_key().public_bytes(
                serialization.Encoding.X962,
                serialization.PublicFormat.UncompressedPoint,
            )
            data = {
                "private_pem": priv_pem,
                "public_b64u": b64u_encode(pub_raw),
                "subject": "mailto:ikisugi@localhost",
            }
            if vp is not None:
                vp.parent.mkdir(parents=True, exist_ok=True)
                vp.write_text(json.dumps(data, indent=2), encoding="utf-8")
                try:
                    os.chmod(vp, 0o600)
                except OSError:
                    pass
            else:
                self._mem_vapid = dict(data)
            return data

    def public_key(self) -> str:
        return self.load_or_create_vapid().get("public_b64u", "")

    def load_prefs(self) -> dict[str, bool]:
        with self._lock:
            pp = self._path("notify_prefs.json")
            if pp is None:
                return dict(self._mem_prefs)
            if not pp.exists():
                return dict(DEFAULT_PREFS)
            try:
                saved = json.loads(pp.read_text(encoding="utf-8"))
                out = dict(DEFAULT_PREFS)
                for k in out:
                    if k in saved:
                        out[k] = bool(saved[k])
                return out
            except Exception:
                return dict(DEFAULT_PREFS)

    def save_prefs(self, prefs: dict[str, Any]) -> dict[str, bool]:
        clean = dict(DEFAULT_PREFS)
        for k in clean:
            if k in prefs:
                clean[k] = bool(prefs[k])
        with self._lock:
            pp = self._path("notify_prefs.json")
            if pp is None:
                self._mem_prefs = dict(clean)
            else:
                pp.parent.mkdir(parents=True, exist_ok=True)
                pp.write_text(json.dumps(clean, indent=2), encoding="utf-8")
        return clean

    def load_subscriptions(self) -> list[dict[str, Any]]:
        with self._lock:
            sp = self._path("subscriptions.json")
            if sp is None:
                return [dict(s) for s in self._mem_subs]
            if not sp.exists():
                return []
            try:
                raw = json.loads(sp.read_text(encoding="utf-8"))
                return raw if isinstance(raw, list) else []
            except Exception:
                return []

    def _write_subscriptions_locked(self, subs: list[dict[str, Any]]) -> None:
        sp = self._path("subscriptions.json")
        if sp is None:
            self._mem_subs = subs
            return
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(subs, indent=2), encoding="utf-8")
        try:
            os.chmod(sp, 0o600)
        except OSError:
            pass

    def save_subscription(self, sub: dict[str, Any]) -> int:
        if not isinstance(sub, dict):
            raise ValueError("subscription must be a JSON object")
        ep = sub.get("endpoint")
        keys = sub.get("keys")
        if not isinstance(ep, str) or not ep.startswith(("https://", "http://")):
            raise ValueError("Missing or invalid subscription endpoint")
        if not isinstance(keys, dict) or not keys.get("p256dh") or not keys.get("auth"):
            raise ValueError("Missing subscription encryption keys")
        entry = {
            "endpoint": ep,
            "keys": {"p256dh": str(keys["p256dh"]), "auth": str(keys["auth"])},
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with self._lock:
            sp = self._path("subscriptions.json")
            if sp is not None and sp.exists():
                try:
                    subs = json.loads(sp.read_text(encoding="utf-8"))
                    if not isinstance(subs, list):
                        subs = []
                except Exception:
                    subs = []
            else:
                subs = list(self._mem_subs)
            subs = [s for s in subs if s.get("endpoint") != ep]
            subs.append(entry)
            self._write_subscriptions_locked(subs)
            return len(subs)

    def remove_subscription(self, endpoint: str) -> int:
        with self._lock:
            sp = self._path("subscriptions.json")
            if sp is not None and sp.exists():
                try:
                    subs = json.loads(sp.read_text(encoding="utf-8"))
                    if not isinstance(subs, list):
                        subs = []
                except Exception:
                    subs = []
            else:
                subs = list(self._mem_subs)
            subs = [s for s in subs if s.get("endpoint") != endpoint]
            self._write_subscriptions_locked(subs)
            return len(subs)

    def clear_all_subscriptions(self) -> int:
        with self._lock:
            sp = self._path("subscriptions.json")
            if sp is not None and sp.exists():
                try:
                    subs = json.loads(sp.read_text(encoding="utf-8"))
                    n = len(subs) if isinstance(subs, list) else 0
                except Exception:
                    n = 0
            else:
                n = len(self._mem_subs)
            self._write_subscriptions_locked([])
            return n

    def broadcast_push(
        self,
        title: str,
        body: str,
        *,
        event: str = "test",
        url: str = "/",
        tag: str = "ikisugi",
        job_id: str = "",
        force: bool = False,
    ) -> dict[str, Any]:
        if not CRYPTO_AVAILABLE:
            return {"sent": 0, "failed": 0, "supported": False, "message": "cryptography package not installed"}
        prefs = self.load_prefs()
        if not force and event != "test" and event in prefs and not prefs[event]:
            return {"sent": 0, "failed": 0, "skipped_by_pref": True}
        subs = self.load_subscriptions()
        if not subs:
            return {"sent": 0, "failed": 0, "message": "No subscribed devices"}
        vapid = self.load_or_create_vapid()
        payload = {
            "title": title,
            "body": body,
            "tag": tag,
            "url": url,
            "event": event,
            "jobId": job_id,
            "ts": int(time.time()),
        }
        sent, failed = 0, 0
        errors = []
        stale = []
        for sub in subs:
            ok, code, msg = send_web_push(sub, payload, vapid)
            if ok:
                sent += 1
            else:
                failed += 1
                errors.append({"code": code, "msg": msg})
                if code in (404, 410):
                    stale.append(sub["endpoint"])
        for ep in stale:
            self.remove_subscription(ep)
        return {"sent": sent, "failed": failed, "removed_stale": len(stale), "errors": errors}

    def broadcast_async(self, **kwargs: Any) -> None:
        if not CRYPTO_AVAILABLE:
            return
        threading.Thread(target=self.broadcast_push, kwargs=kwargs, daemon=True, name="ikisugi-webpush").start()
