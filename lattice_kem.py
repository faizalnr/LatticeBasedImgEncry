"""
lattice_kem.py - Educational Module-LWE Key Encapsulation Mechanism (Kyber-512-like).

Ring       : R_q = Z_q[x] / (x^256 + 1),  q = 3329
Module rank: k = 2  (Kyber-512 shape)
Noise      : centered binomial, eta1 = 3 (secret/error), eta2 = 2 (encryption noise)
Transform  : Fujisaki-Okamoto with implicit rejection (CCA-style KEM)

WARNING: teaching/research prototype. It is NOT constant-time, uses no NTT,
no ciphertext compression, and is NOT FIPS-203 (ML-KEM) compatible.
For production use a vetted library (liboqs, ML-KEM in OpenSSL 3.5+, etc.).
"""
import hashlib
import hmac
import os
import numpy as np

N, Q, K = 256, 3329, 2
ETA1, ETA2 = 3, 2

POLY_BYTES = N * 2                      # uint16 per coefficient (uncompressed)
PK_BYTES = 32 + K * POLY_BYTES          # rho || t
CT_BYTES = (K + 1) * POLY_BYTES         # u || v
SK_BYTES = K * POLY_BYTES + PK_BYTES + 32 + 32   # s || pk || H(pk) || z


# ----------------------------------------------------------------- hashes
def H(data: bytes) -> bytes:
    return hashlib.sha3_256(data).digest()


def G(data: bytes):
    d = hashlib.sha3_512(data).digest()
    return d[:32], d[32:]


def KDF(data: bytes, n: int = 32) -> bytes:
    return hashlib.shake_256(data).digest(n)


# ------------------------------------------------------------ polynomials
def poly_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Negacyclic convolution: a*b mod (x^N + 1, Q). Schoolbook via np.convolve."""
    c = np.convolve(a, b)               # length 2N-1, int64 (max ~2.8e9, no overflow)
    r = c[:N].copy()
    r[:N - 1] -= c[N:]                  # x^N = -1
    return r % Q


def _uniform_poly(seed: bytes) -> np.ndarray:
    """Rejection-sample 12-bit values < Q from SHAKE-128 (public matrix entries)."""
    length = 672
    while True:
        buf = np.frombuffer(hashlib.shake_128(seed).digest(length), dtype=np.uint8).astype(np.int64)
        b0, b1, b2 = buf[0::3], buf[1::3], buf[2::3]
        m = min(len(b0), len(b1), len(b2))
        d1 = b0[:m] | ((b1[:m] & 0x0F) << 8)
        d2 = (b1[:m] >> 4) | (b2[:m] << 4)
        cand = np.stack([d1, d2], axis=1).reshape(-1)
        cand = cand[cand < Q]
        if len(cand) >= N:
            return cand[:N]
        length *= 2


def _cbd(seed: bytes, eta: int) -> np.ndarray:
    """Centered binomial distribution with parameter eta, values mod Q."""
    buf = hashlib.shake_256(seed).digest(64 * eta)
    bits = np.unpackbits(np.frombuffer(buf, dtype=np.uint8), bitorder="little").astype(np.int64)
    bits = bits.reshape(N, 2 * eta)
    return (bits[:, :eta].sum(1) - bits[:, eta:].sum(1)) % Q


def _gen_matrix(rho: bytes) -> np.ndarray:
    A = np.zeros((K, K, N), dtype=np.int64)
    for i in range(K):
        for j in range(K):
            A[i, j] = _uniform_poly(rho + bytes([j, i]))
    return A


def _noise_vec(seed: bytes, nonce0: int, eta: int) -> np.ndarray:
    return np.stack([_cbd(seed + bytes([nonce0 + i]), eta) for i in range(K)])


def _matvec(A, v, transpose=False):
    out = np.zeros((K, N), dtype=np.int64)
    for i in range(K):
        for j in range(K):
            a = A[j, i] if transpose else A[i, j]
            out[i] = (out[i] + poly_mul(a, v[j])) % Q
    return out


def _dot(a, b):
    acc = np.zeros(N, dtype=np.int64)
    for i in range(K):
        acc = (acc + poly_mul(a[i], b[i])) % Q
    return acc


def _pack(arr: np.ndarray) -> bytes:
    return arr.astype("<u2").tobytes()


def _unpack(b: bytes, shape) -> np.ndarray:
    return np.frombuffer(b, dtype="<u2").astype(np.int64).reshape(shape)


# ------------------------------------------------- message <-> polynomial
def _encode_msg(m: bytes) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(m, dtype=np.uint8), bitorder="little").astype(np.int64)
    return bits * ((Q + 1) // 2)        # 0 or 1665


def _decode_msg(poly: np.ndarray) -> bytes:
    bits = ((2 * poly + Q // 2) // Q) & 1
    return np.packbits(bits.astype(np.uint8), bitorder="little").tobytes()


# ----------------------------------------------------- IND-CPA public key enc
def _pke_keygen(d: bytes):
    rho, sigma = G(d)
    A = _gen_matrix(rho)
    s = _noise_vec(sigma, 0, ETA1)
    e = _noise_vec(sigma, K, ETA1)
    t = (_matvec(A, s) + e) % Q                       # t = A s + e  (the LWE sample)
    return rho + _pack(t), _pack(s)


def _pke_enc(pk: bytes, m: bytes, coins: bytes) -> bytes:
    rho, t = pk[:32], _unpack(pk[32:], (K, N))
    A = _gen_matrix(rho)
    r = _noise_vec(coins, 0, ETA1)
    e1 = _noise_vec(coins, K, ETA2)
    e2 = _cbd(coins + bytes([2 * K]), ETA2)
    u = (_matvec(A, r, transpose=True) + e1) % Q      # u = A^T r + e1
    v = (_dot(t, r) + e2 + _encode_msg(m)) % Q        # v = t^T r + e2 + m*q/2
    return _pack(u) + _pack(v)


def _pke_dec(sk_s: bytes, ct: bytes) -> bytes:
    s = _unpack(sk_s, (K, N))
    u = _unpack(ct[:K * POLY_BYTES], (K, N))
    v = _unpack(ct[K * POLY_BYTES:], (N,))
    return _decode_msg((v - _dot(s, u)) % Q)          # = m*q/2 + small noise


# ------------------------------------------------------------- the KEM
def keygen():
    """Returns (public_key, secret_key) as bytes."""
    pk, s = _pke_keygen(os.urandom(32))
    z = os.urandom(32)
    return pk, s + pk + H(pk) + z


def encaps(pk: bytes):
    """Returns (ciphertext, shared_secret_32B)."""
    assert len(pk) == PK_BYTES, "bad public key length"
    m = H(os.urandom(32))
    kbar, coins = G(m + H(pk))
    ct = _pke_enc(pk, m, coins)
    return ct, KDF(kbar + H(ct))


def decaps(sk: bytes, ct: bytes) -> bytes:
    """Re-encryption check (FO). On failure returns a pseudorandom key (implicit rejection)."""
    assert len(sk) == SK_BYTES and len(ct) == CT_BYTES
    s = sk[:K * POLY_BYTES]
    pk = sk[K * POLY_BYTES:K * POLY_BYTES + PK_BYTES]
    h = sk[K * POLY_BYTES + PK_BYTES:K * POLY_BYTES + PK_BYTES + 32]
    z = sk[-32:]
    m2 = _pke_dec(s, ct)
    kbar, coins = G(m2 + h)
    ct2 = _pke_enc(pk, m2, coins)
    if hmac.compare_digest(ct, ct2):
        return KDF(kbar + H(ct))
    return KDF(z + H(ct))


if __name__ == "__main__":
    import time
    pk, sk = keygen()
    t0 = time.time()
    ok = 0
    trials = 100
    for _ in range(trials):
        ct, ss = encaps(pk)
        ok += decaps(sk, ct) == ss
    print(f"KEM correctness: {ok}/{trials}  |pk|={len(pk)}B |ct|={len(ct)}B |sk|={len(sk)}B  "
          f"{(time.time()-t0)/trials*1000:.1f} ms per encaps+decaps")
