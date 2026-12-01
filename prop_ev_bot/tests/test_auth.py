import base64

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from src.kalshi.auth import AuthError, Signer

PATH = "/trade-api/v2/portfolio/orders"


def _pem(key):
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())


def test_ed25519_signature_verifies_and_ignores_the_query_string():
    key = Ed25519PrivateKey.generate()
    s = Signer.from_pem("key-id", _pem(key))
    assert s.algorithm == "ed25519"
    h = s.headers("get", "https://external-api.demo.kalshi.co" + PATH + "?limit=5", timestamp_ms=1700000000000)
    assert h["KALSHI-ACCESS-KEY"] == "key-id" and h["KALSHI-ACCESS-TIMESTAMP"] == "1700000000000"
    key.public_key().verify(base64.b64decode(h["KALSHI-ACCESS-SIGNATURE"]), b"1700000000000GET" + PATH.encode())      # raises if wrong
    assert len(base64.b64decode(h["KALSHI-ACCESS-SIGNATURE"])) == 64


def test_rsa_pss_signature_verifies_with_kalshis_parameters():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    s = Signer.from_pem("key-id", _pem(key))
    assert s.algorithm == "rsa-pss"
    h = s.headers("POST", PATH, timestamp_ms=1700000000000)
    key.public_key().verify(base64.b64decode(h["KALSHI-ACCESS-SIGNATURE"]), b"1700000000000POST" + PATH.encode(),
                            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH), hashes.SHA256())


def test_bad_keys_are_refused(tmp_path):
    with pytest.raises(AuthError):
        Signer("", Ed25519PrivateKey.generate())
    with pytest.raises(AuthError):
        Signer("k", ec.generate_private_key(ec.SECP256R1()))           # a key type Kalshi does not accept
    with pytest.raises(AuthError):
        Signer.from_file("k", str(tmp_path / "missing.key"))
