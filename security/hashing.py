"""SHA-256 hashing for evidence verification."""
import hashlib
import os

def hash_file(filepath: str) -> str:
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()

def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()

def verify_file(filepath: str, expected_hash: str) -> bool:
    return hash_file(filepath) == expected_hash
