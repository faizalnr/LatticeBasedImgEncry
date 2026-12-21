"""
image_crypto.py - Hybrid image encryption: lattice KEM protects the key, a
SHAKE-256 stream cipher + HMAC encrypts/authenticates the pixels.

Why hybrid?  Encrypting every pixel bit with LWE would expand a 200 KB image by
several hundred times. The standard (and NIST-recommended) design is:
    lattice KEM  -> small secret key   ;   fast symmetric cipher -> bulk data

Blob format (what goes to off-chain storage):
    MAGIC(5) | height(4) | width(4) | channels(1) | nonce(16) | ciphertext | tag(32)
"""
import hashlib
import hmac
import os
import struct
import numpy as np

import lattice_kem as kem

MAGIC = b"LIMG1"
HEADER_LEN = len(MAGIC) + 4 + 4 + 1 + 16


def _kdf(key: bytes, label: bytes, n: int) -> bytes:
    return hashlib.shake_256(label + key).digest(n)


def _xor(a: bytes, b: bytes) -> bytes:
    return (np.frombuffer(a, np.uint8) ^ np.frombuffer(b, np.uint8)).tobytes()


# ---------------------------------------------------------------- image <-> blob
def encrypt_image(img: np.ndarray, dek: bytes = None, nonce: bytes = None):
    """Encrypt an HxW or HxWxC uint8 array. Returns (blob, dek). A fresh key per image
    unless dek/nonce are supplied (only for controlled experiments such as fixed-key NPCR)."""
    img = np.ascontiguousarray(img, dtype=np.uint8)
    h, w = img.shape[:2]
    c = 1 if img.ndim == 2 else img.shape[2]
    dek = dek or os.urandom(32)
    nonce = nonce or os.urandom(16)
    header = MAGIC + struct.pack(">IIB", h, w, c) + nonce
    pt = img.tobytes()
    keystream = hashlib.shake_256(_kdf(dek, b"enc", 32) + nonce).digest(len(pt))
    ct = _xor(pt, keystream)
    tag = hmac.new(_kdf(dek, b"mac", 32), header + ct, hashlib.sha3_256).digest()
    return header + ct + tag, dek


def decrypt_image(blob: bytes, dek: bytes) -> np.ndarray:
    if blob[:len(MAGIC)] != MAGIC:
        raise ValueError("not an encrypted-image blob")
    header, ct, tag = blob[:HEADER_LEN], blob[HEADER_LEN:-32], blob[-32:]
    expect = hmac.new(_kdf(dek, b"mac", 32), header + ct, hashlib.sha3_256).digest()
    if not hmac.compare_digest(tag, expect):
        raise ValueError("authentication failed: wrong key or tampered ciphertext")
    h, w, c = struct.unpack(">IIB", header[len(MAGIC):len(MAGIC) + 9])
    nonce = header[-16:]
    pt = _xor(ct, hashlib.shake_256(_kdf(dek, b"enc", 32) + nonce).digest(len(ct)))
    arr = np.frombuffer(pt, np.uint8)
    return arr.reshape(h, w) if c == 1 else arr.reshape(h, w, c)


def cipher_as_image(blob: bytes) -> np.ndarray:
    """Visualise the ciphertext body as an image (for figures / statistics)."""
    h, w, c = struct.unpack(">IIB", blob[len(MAGIC):len(MAGIC) + 9])
    body = np.frombuffer(blob[HEADER_LEN:-32], np.uint8)
    return body.reshape(h, w) if c == 1 else body.reshape(h, w, c)


# ------------------------------------------------------------ lattice key wrap
def wrap_secret(recipient_kem_pk: bytes, secret: bytes):
    """KEM-encapsulate to the recipient and mask `secret` with the shared key."""
    ct, ss = kem.encaps(recipient_kem_pk)
    return ct, _xor(secret, _kdf(ss, b"wrap", len(secret)))


def unwrap_secret(kem_sk: bytes, kem_ct: bytes, wrapped: bytes) -> bytes:
    ss = kem.decaps(kem_sk, kem_ct)
    return _xor(wrapped, _kdf(ss, b"wrap", len(wrapped)))


def commit_plain(img: np.ndarray, salt: bytes) -> bytes:
    """Salted commitment to the plaintext (hiding + binding); published on-chain."""
    return hashlib.sha3_256(b"plain" + salt + np.ascontiguousarray(img, np.uint8).tobytes()).digest()


# ------------------------------------------------------------------- metrics
def entropy(x: np.ndarray) -> float:
    p = np.bincount(x.ravel(), minlength=256) / x.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def adjacent_correlation(x: np.ndarray, direction="h") -> float:
    ch = x if x.ndim == 2 else x[..., 0]
    a, b = (ch[:, :-1], ch[:, 1:]) if direction == "h" else (ch[:-1, :], ch[1:, :])
    return float(np.corrcoef(a.ravel().astype(float), b.ravel().astype(float))[0, 1])


def chi_square_uniform(x: np.ndarray) -> float:
    """Chi-square vs. a uniform histogram. For 255 d.o.f., 5% critical value = 293.25."""
    obs = np.bincount(x.ravel(), minlength=256).astype(float)
    exp = x.size / 256.0
    return float(((obs - exp) ** 2 / exp).sum())


def npcr_uaci(c1: np.ndarray, c2: np.ndarray):
    """Number of Pixels Change Rate / Unified Average Changing Intensity (in %)."""
    d = c1 != c2
    npcr = d.mean() * 100
    uaci = (np.abs(c1.astype(float) - c2.astype(float)) / 255).mean() * 100
    return float(npcr), float(uaci)
