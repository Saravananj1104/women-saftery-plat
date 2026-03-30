"""Unit tests for AES, RSA, and SHA-256 modules."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
from security.aes import encrypt, decrypt
from security.hashing import hash_text, hash_bytes, verify_file
from security.rsa_crypto import generate_keypair, rsa_encrypt, rsa_decrypt


class TestAES:
    def test_encrypt_returns_dict(self):
        result = encrypt("hello world")
        assert "iv" in result
        assert "ciphertext" in result

    def test_encrypt_decrypt_roundtrip(self):
        msg = "A man was following me from the metro station."
        enc = encrypt(msg)
        dec = decrypt(enc)
        assert dec == msg

    def test_different_ivs_each_time(self):
        e1 = encrypt("same message")
        e2 = encrypt("same message")
        assert e1["iv"] != e2["iv"]

    def test_unicode_text(self):
        msg = "हिंदी में शिकायत: पीछा किया जा रहा है"
        enc = encrypt(msg)
        dec = decrypt(enc)
        assert dec == msg

    def test_long_text(self):
        msg = "A " * 500
        enc = encrypt(msg)
        dec = decrypt(enc)
        assert dec.strip() == msg.strip()

    def test_empty_string(self):
        enc = encrypt("")
        dec = decrypt(enc)
        assert dec == ""


class TestHashing:
    def test_hash_text_is_64_chars(self):
        h = hash_text("test")
        assert len(h) == 64

    def test_hash_deterministic(self):
        assert hash_text("abc") == hash_text("abc")

    def test_different_inputs_different_hash(self):
        assert hash_text("abc") != hash_text("abcd")

    def test_hash_bytes(self):
        data = b"binary evidence data"
        h = hash_bytes(data)
        assert len(h) == 64

    def test_verify_file(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_bytes(b"test evidence content")
        from security.hashing import hash_file
        h = hash_file(str(f))
        assert verify_file(str(f), h) is True
        assert verify_file(str(f), "wronghash") is False


class TestRSA:
    def test_keypair_generation(self):
        priv, pub = generate_keypair()
        assert "BEGIN RSA PRIVATE KEY" in priv
        assert "BEGIN PUBLIC KEY" in pub

    def test_encrypt_decrypt_roundtrip(self):
        priv, pub = generate_keypair()
        message = "Secret AES key: abc123"
        ct = rsa_encrypt(message, pub)
        pt = rsa_decrypt(ct, priv)
        assert pt == message

    def test_ciphertext_is_base64(self):
        import base64
        _, pub = generate_keypair()
        ct = rsa_encrypt("hello", pub)
        decoded = base64.b64decode(ct)
        assert len(decoded) > 0

    def test_wrong_key_fails(self):
        priv1, pub1 = generate_keypair()
        priv2, pub2 = generate_keypair()
        ct = rsa_encrypt("hello", pub1)
        with pytest.raises(Exception):
            rsa_decrypt(ct, priv2)
