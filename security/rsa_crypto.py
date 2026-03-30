"""RSA key generation and encryption for AES key exchange."""
from cryptography.hazmat.primitives.asymmetric import rsa, padding as apadding
from cryptography.hazmat.primitives import serialization, hashes
from cryptography.hazmat.backends import default_backend
import base64

def generate_keypair():
    private_key = rsa.generate_private_key(
        public_exponent=65537, key_size=2048, backend=default_backend()
    )
    pub_pem = private_key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    ).decode()
    priv_pem = private_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption()
    ).decode()
    return priv_pem, pub_pem

def rsa_encrypt(message: str, pub_pem: str) -> str:
    from cryptography.hazmat.primitives.serialization import load_pem_public_key
    pub = load_pem_public_key(pub_pem.encode(), backend=default_backend())
    ct = pub.encrypt(message.encode(), apadding.OAEP(
        mgf=apadding.MGF1(algorithm=hashes.SHA256()),
        algorithm=hashes.SHA256(), label=None
    ))
    return base64.b64encode(ct).decode()

def rsa_decrypt(ciphertext_b64: str, priv_pem: str) -> str:
    from cryptography.hazmat.primitives.serialization import load_pem_private_key
    priv = load_pem_private_key(priv_pem.encode(), password=None, backend=default_backend())
    ct = base64.b64decode(ciphertext_b64)
    return priv.decrypt(ct, apadding.OAEP(
        mgf=apadding.MGF1(algorithm=hashes.SHA256()),
        algorithm=hashes.SHA256(), label=None
    )).decode()
