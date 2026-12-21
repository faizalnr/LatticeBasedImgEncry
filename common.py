"""common.py - shared helpers: image loading, baseline ciphers, statistical metrics.

Used by all four programs. The proposed system itself lives in lattice_kem.py,
image_crypto.py and ledger.py.
"""
import glob
import hashlib
import os
import time

import numpy as np
from PIL import Image
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305

import image_crypto as ic

try:                                   # numba makes the chaotic baseline ~100x faster
    import numba as nb
    _jit = nb.njit(cache=True)
except ImportError:                    # pure-Python fallback (slow, but correct)
    def _jit(f):
        return f

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


# ------------------------------------------------------------------ image I/O
def load_rgb(path):
    """Read any image as an HxWx3 uint8 array."""
    with Image.open(path) as im:
        return np.ascontiguousarray(np.array(im.convert("RGB")), dtype=np.uint8)


def list_images(folder, dedupe=False):
    """Return [(class_label, path)] for images below `folder`; class = parent directory name.
    dedupe=True keeps one file per identical byte content (useful for datasets with copies)."""
    out, seen = [], set()
    for f in sorted(glob.glob(os.path.join(folder, "**", "*"), recursive=True)):
        if os.path.isfile(f) and f.lower().endswith(IMG_EXT):
            if dedupe:
                h = hashlib.sha256(open(f, "rb").read()).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
            out.append((os.path.basename(os.path.dirname(f)), f))
    return out


def stable_seed(s):
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")


# -------------------------------------------------------- chaotic baseline (logistic map)
@_jit
def _logistic_seq(x0, mu, n):
    x = x0
    for _ in range(1000):
        x = mu * x * (1.0 - x)
    out = np.empty(n)
    for i in range(n):
        x = mu * x * (1.0 - x)
        out[i] = x
    return out


@_jit
def _chaos_encrypt(buf, x0, y0, iv):
    n = buf.size
    xs = _logistic_seq(x0, 3.99999, n)
    ys = _logistic_seq(y0, 3.99999, n)
    p = buf.copy()
    for i in range(n - 1, 0, -1):                  # chaotic Fisher-Yates permutation
        j = int(xs[i] * (i + 1))
        if j > i:
            j = i
        t = p[i]; p[i] = p[j]; p[j] = t
    c = np.empty(n, np.uint8)
    prev = iv
    for i in range(n):                             # plaintext-dependent chained diffusion
        k = int(ys[i] * 1e12) % 256
        v = (int(p[i]) ^ k ^ prev) & 255
        c[i] = v
        prev = v
    return c


@_jit
def _chaos_decrypt(c, x0, y0, iv):
    n = c.size
    xs = _logistic_seq(x0, 3.99999, n)
    ys = _logistic_seq(y0, 3.99999, n)
    p = np.empty(n, np.uint8)
    prev = iv
    for i in range(n):
        k = int(ys[i] * 1e12) % 256
        p[i] = (int(c[i]) ^ k ^ prev) & 255
        prev = int(c[i])
    for i in range(1, n):
        j = int(xs[i] * (i + 1))
        if j > i:
            j = i
        t = p[i]; p[i] = p[j]; p[j] = t
    return p


# ---------------------------------------------------------------- method wrappers
# Each method offers keygen / enc / dec / view (ciphertext as an image) / size.
class Proposed:
    name = "Proposed"
    fresh_ok = True
    def keygen(self): return (os.urandom(32), os.urandom(16))
    def enc(self, img, k): return ic.encrypt_image(img, dek=k[0], nonce=k[1])[0]
    def view(self, ct, shape): return ic.cipher_as_image(ct)
    def dec(self, ct, k, shape): return ic.decrypt_image(ct, k[0])
    def size(self, ct, img): return len(ct)


class AEAD:
    fresh_ok = True
    def __init__(self, name, cls, nlen): self.name, self.cls, self.nlen = name, cls, nlen
    def keygen(self): return (os.urandom(32), os.urandom(self.nlen))
    def enc(self, img, k): return self.cls(k[0]).encrypt(k[1], img.tobytes(), None)
    def view(self, ct, shape): return np.frombuffer(ct[:-16], np.uint8).reshape(shape)
    def dec(self, ct, k, shape): return np.frombuffer(self.cls(k[0]).decrypt(k[1], ct, None), np.uint8).reshape(shape)
    def size(self, ct, img): return len(ct)


class ECB:
    """Deliberately weak control: shows why block-cipher mode matters for images."""
    name = "AES-256-ECB"
    fresh_ok = True
    def keygen(self): return (os.urandom(32),)
    def enc(self, img, k):
        d = img.tobytes(); pad = (-len(d)) % 16
        e = Cipher(algorithms.AES(k[0]), modes.ECB()).encryptor()
        return e.update(d + b"\0" * pad) + e.finalize()
    def view(self, ct, shape): return np.frombuffer(ct[:int(np.prod(shape))], np.uint8).reshape(shape)
    def dec(self, ct, k, shape):
        e = Cipher(algorithms.AES(k[0]), modes.ECB()).decryptor()
        d = e.update(ct) + e.finalize()
        return np.frombuffer(d[:int(np.prod(shape))], np.uint8).reshape(shape)
    def size(self, ct, img): return len(ct)


class Chaotic:
    """Two logistic maps (permutation + chained diffusion). Key = (x0, y0, iv): about 2^106 nominal."""
    name = "Chaotic (logistic)"
    fresh_ok = False        # the key is the whole secret; a fresh-key NPCR is not meaningful for it
    def keygen(self):
        r = np.random.default_rng(int.from_bytes(os.urandom(8), "big"))
        return (0.05 + 0.9 * r.random(), 0.05 + 0.9 * r.random(), int(r.integers(0, 256)))
    def enc(self, img, k): return _chaos_encrypt(np.ascontiguousarray(img).reshape(-1), k[0], k[1], k[2])
    def view(self, ct, shape): return ct.reshape(shape)
    def dec(self, ct, k, shape): return _chaos_decrypt(ct, k[0], k[1], k[2]).reshape(shape)
    def size(self, ct, img): return ct.size


METHODS = [Proposed(), AEAD("AES-256-GCM", AESGCM, 12), AEAD("ChaCha20-Poly1305", ChaCha20Poly1305, 12),
           ECB(), Chaotic()]
METHOD_NAMES = [m.name for m in METHODS]
COLORS = {"Plain": "#7f7f7f", "Proposed": "#b5472b", "AES-256-GCM": "#3b6ea5",
          "ChaCha20-Poly1305": "#2e8b6e", "AES-256-ECB": "#d9a521", "Chaotic (logistic)": "#7b5ea7"}


# --------------------------------------------------------------------- metrics
def sample_pairs(h, w, n, rng):
    """Random pixel positions for adjacent-pair correlation (H, V, D directions)."""
    out = {}
    for nm, (dy, dx) in dict(H=(0, 1), V=(1, 0), D=(1, 1)).items():
        r = rng.integers(0, h - dy, n); c = rng.integers(0, w - dx, n)
        out[nm] = (r, c, dy, dx)
    return out


def corr(a, pairs):
    """Adjacent-pixel correlation averaged over the three colour channels."""
    res = {}
    for nm, (r, c, dy, dx) in pairs.items():
        x = a[r, c].astype(np.float64); y = a[r + dy, c + dx].astype(np.float64)
        vals = []
        for ch in range(x.shape[1]):
            if x[:, ch].std() > 0 and y[:, ch].std() > 0:
                vals.append(np.corrcoef(x[:, ch], y[:, ch])[0, 1])
        res["c" + nm] = float(np.mean(vals)) if vals else float("nan")
    return res


def evaluate_methods(img, seed_text, n_pairs=10000, methods=None, keep=False):
    """Encrypt `img` with every method and measure everything used in the article.

    Returns one dict per method (plus 'Plain'). keep=True also stores ciphertext views and
    decrypted images (needed for figures; do not use on big datasets - memory).
    """
    methods = methods or METHODS
    h, w, _ = img.shape
    rng = np.random.default_rng(stable_seed(seed_text))
    pairs = sample_pairs(h, w, n_pairs, rng)
    r, c, ch = int(rng.integers(0, h)), int(rng.integers(0, w)), int(rng.integers(0, 3))
    img2 = img.copy(); img2[r, c, ch] ^= 1              # one-bit change for NPCR/UACI
    rows = [dict(method="Plain", entropy=ic.entropy(img), chi2=ic.chi_square_uniform(img), **corr(img, pairs))]
    if keep:
        rows[0]["view"] = img
    for m in methods:
        k1 = m.keygen()
        t0 = time.perf_counter(); ct = m.enc(img, k1); te = time.perf_counter() - t0
        v = m.view(ct, img.shape)
        t0 = time.perf_counter(); rec = m.dec(ct, k1, img.shape); td = time.perf_counter() - t0
        row = dict(method=m.name, entropy=ic.entropy(v), chi2=ic.chi_square_uniform(v), **corr(v, pairs),
                   t_enc_ms=te * 1e3, t_dec_ms=td * 1e3, overhead_B=m.size(ct, img) - img.nbytes,
                   roundtrip_ok=bool(np.array_equal(rec, img)))
        row["npcr_fixed"], row["uaci_fixed"] = ic.npcr_uaci(v, m.view(m.enc(img2, k1), img.shape))   # same key
        if m.fresh_ok:                                                                               # fresh key
            row["npcr_fresh"], row["uaci_fresh"] = ic.npcr_uaci(v, m.view(m.enc(img2, m.keygen()), img.shape))
        if keep:
            row["view"], row["decrypted"] = v, rec
        rows.append(row)
    return rows
