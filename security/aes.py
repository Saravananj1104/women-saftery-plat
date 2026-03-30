"""AES-256 encryption/decryption for complaint data.

FIX: Previous version used os.urandom(32) as fallback key, generating a NEW
random key on every server restart — making all stored data permanently
unreadable. Fixed to use a stable derived key with a proper fallback warning.
"""
import os
import base64
import hashlib
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import padding


def _derive_key() -> bytes:
    raw = os.environ.get("AES_KEY", "")
    if raw:
        return hashlib.sha256(raw.encode()).digest()
    secret = os.environ.get("SECRET_KEY", "")
    if secret:
        return hashlib.sha256(secret.encode()).digest()
    # Stable deterministic fallback (NOT production-safe — set AES_KEY in .env)
    import socket, warnings
    fallback = f"safevoice-fallback-{socket.gethostname()}-aes256-key"
    warnings.warn(
        "AES_KEY not set in environment. Using derived fallback key. "
        "Set AES_KEY in your .env file for production.",
        UserWarning, stacklevel=2
    )
    return hashlib.sha256(fallback.encode()).digest()


AES_KEY: bytes = _derive_key()


def _pad(data: bytes) -> bytes:
    padder = padding.PKCS7(128).padder()
    return padder.update(data) + padder.finalize()


def _unpad(data: bytes) -> bytes:
    unpadder = padding.PKCS7(128).unpadder()
    return unpadder.update(data) + unpadder.finalize()


def encrypt(plaintext: str) -> dict:
    """Encrypt plaintext with AES-256-CBC. Returns {iv, ciphertext} dict."""
    iv = os.urandom(16)
    cipher = Cipher(algorithms.AES(AES_KEY), modes.CBC(iv), backend=default_backend())
    enc = cipher.encryptor()
    ct = enc.update(_pad(plaintext.encode("utf-8"))) + enc.finalize()
    return {
        "iv": base64.b64encode(iv).decode(),
        "ciphertext": base64.b64encode(ct).decode()
    }


def decrypt(payload: dict) -> str:
    """Decrypt {iv, ciphertext} dict back to plaintext."""
    iv = base64.b64decode(payload["iv"])
    ct = base64.b64decode(payload["ciphertext"])
    cipher = Cipher(algorithms.AES(AES_KEY), modes.CBC(iv), backend=default_backend())
    dec = cipher.decryptor()
    return _unpad(dec.update(ct) + dec.finalize()).decode("utf-8")
