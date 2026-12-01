"""Request signing for the Kalshi Trade API: Ed25519 (Kalshi's default) and RSA-PSS (older keys).

Kalshi verifies with whichever public key is registered; the client signs with whatever private key it is given. The
text signed is `timestamp_ms + METHOD + path`, where path is the full path including /trade-api/v2 and WITHOUT the
query string. Ed25519 signs the text directly; RSA uses PSS with SHA-256, MGF1(SHA-256) and salt length = digest
length. The timestamp must be within 30 seconds of Kalshi's clock.
"""
from __future__ import annotations

import base64
import time
from pathlib import Path
from urllib.parse import urlparse

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey


class AuthError(RuntimeError):
    pass


class Signer:
    def __init__(self, key_id: str, private_key):
        if not key_id:
            raise AuthError("KALSHI_API_KEY_ID is empty")
        if not isinstance(private_key, (Ed25519PrivateKey, RSAPrivateKey)):
            raise AuthError(f"unsupported key type {type(private_key).__name__}: Kalshi accepts Ed25519 and RSA")
        self.key_id, self.key = key_id, private_key

    @property
    def algorithm(self) -> str:
        return "ed25519" if isinstance(self.key, Ed25519PrivateKey) else "rsa-pss"

    @classmethod
    def from_pem(cls, key_id: str, pem: bytes, password: bytes | None = None) -> "Signer":
        # the PEM header does not say which type it is (PKCS#8 holds either), so let the parser decide
        return cls(key_id, serialization.load_pem_private_key(pem, password=password))

    @classmethod
    def from_file(cls, key_id: str, path: str, password: bytes | None = None) -> "Signer":
        p = Path(path).expanduser()
        if not p.is_file():
            raise AuthError(f"private key file not found: {p}")
        return cls.from_pem(key_id, p.read_bytes(), password)

    def sign(self, text: str) -> str:
        msg = text.encode("utf-8")
        if isinstance(self.key, Ed25519PrivateKey):
            sig = self.key.sign(msg)
        else:
            sig = self.key.sign(msg, padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH), hashes.SHA256())
        return base64.b64encode(sig).decode("ascii")

    def headers(self, method: str, url_or_path: str, timestamp_ms: int | None = None) -> dict:
        """The three KALSHI-ACCESS-* headers for one request. Accepts a full URL or a path; the query is dropped."""
        path = urlparse(url_or_path).path
        ts = str(int(time.time() * 1000) if timestamp_ms is None else timestamp_ms)
        return {"KALSHI-ACCESS-KEY": self.key_id, "KALSHI-ACCESS-TIMESTAMP": ts, "KALSHI-ACCESS-SIGNATURE": self.sign(ts + method.upper() + path)}


def signer_from_settings(settings) -> Signer | None:
    """A signer if a key is configured, else None (public market data needs no key)."""
    if not settings.api_key_id or not settings.private_key_path:
        return None
    return Signer.from_file(settings.api_key_id, settings.private_key_path)
