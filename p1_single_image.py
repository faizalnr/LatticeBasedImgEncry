"""Program 1 - proposed system on ONE image, with analysis.

    python p1_single_image.py --image photo.jpg [--out out_single]

Steps: KEM key generation -> hybrid encryption -> key wrap -> salted commitment ->
recipient unwrap/decrypt/verify -> statistics (entropy, chi-square, correlation,
NPCR/UACI) -> attack checks (wrong key, bit flips, header/tag tamper) -> figure + CSV/JSON.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))   # run from any folder
import argparse
import hashlib
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import image_crypto as ic
import lattice_kem as kem
from common import load_rgb, corr, sample_pairs, stable_seed

ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True)
ap.add_argument("--out", default="out_single")
ap.add_argument("--trials", type=int, default=200, help="attack trials per category")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(stable_seed(a.image))

# ------------------------------------------------------------------ 1. encrypt
img = load_rgb(a.image)
h, w, c = img.shape
print(f"Image {os.path.basename(a.image)}: {w}x{h}, {img.nbytes/1e6:.3f} MB raw")

t0 = time.perf_counter(); pk, sk = kem.keygen(); t_keygen = time.perf_counter() - t0     # recipient
t0 = time.perf_counter(); blob, dek = ic.encrypt_image(img); t_enc = time.perf_counter() - t0
salt = os.urandom(32)
secret = dek + salt                                            # what the recipient needs
t0 = time.perf_counter(); kct, wrapped = ic.wrap_secret(pk, secret); t_wrap = time.perf_counter() - t0
commit = ic.commit_plain(img, salt)                            # published on the ledger
chash = hashlib.sha3_256(blob).hexdigest()

# ------------------------------------------------------------------ 2. recipient
t0 = time.perf_counter(); got = ic.unwrap_secret(sk, kct, wrapped); t_unwrap = time.perf_counter() - t0
assert got == secret
dek2, salt2 = got[:32], got[32:]
t0 = time.perf_counter(); rec = ic.decrypt_image(blob, dek2); t_dec = time.perf_counter() - t0
lossless = bool(np.array_equal(rec, img))
commit_ok = ic.commit_plain(rec, salt2) == commit
print(f"lossless={lossless}  commitment_ok={commit_ok}  blob={len(blob)} B (overhead {len(blob)-img.nbytes} B)")
print(f"KEM sizes: pk={len(pk)} B, ct={len(kct)} B, sk={len(sk)} B")

# ------------------------------------------------------------------ 3. statistics
cipher = ic.cipher_as_image(blob)
pairs = sample_pairs(h, w, 10000, rng)
cp, cc = corr(img, pairs), corr(cipher, pairs)
img2 = img.copy()
r, cc_, ch = int(rng.integers(0, h)), int(rng.integers(0, w)), int(rng.integers(0, 3))
img2[r, cc_, ch] ^= 1                                           # one-bit plaintext change
npcr_f, uaci_f = ic.npcr_uaci(cipher, ic.cipher_as_image(ic.encrypt_image(img2)[0]))              # fresh key
npcr_s, uaci_s = ic.npcr_uaci(cipher, ic.cipher_as_image(ic.encrypt_image(img2, dek=dek, nonce=blob[ic.HEADER_LEN-16:ic.HEADER_LEN])[0]))  # same key+nonce
stats = {
    "image": os.path.basename(a.image), "size": f"{w}x{h}", "raw_bytes": int(img.nbytes),
    "entropy_plain": ic.entropy(img), "entropy_cipher": ic.entropy(cipher),
    "chi2_plain": ic.chi_square_uniform(img), "chi2_cipher": ic.chi_square_uniform(cipher),
    "chi2_critical_5pct_255dof": 293.25,
    **{f"corr_plain_{k[1]}": v for k, v in cp.items()}, **{f"corr_cipher_{k[1]}": v for k, v in cc.items()},
    "npcr_fresh_key": npcr_f, "uaci_fresh_key": uaci_f, "npcr_same_key": npcr_s, "uaci_same_key": uaci_s,
    "t_keygen_ms": t_keygen * 1e3, "t_encrypt_ms": t_enc * 1e3, "t_wrap_ms": t_wrap * 1e3,
    "t_unwrap_ms": t_unwrap * 1e3, "t_decrypt_ms": t_dec * 1e3,
    "blob_overhead_bytes": len(blob) - img.nbytes, "kem_pk": len(pk), "kem_ct": len(kct), "kem_sk": len(sk),
    "lossless": lossless, "commitment_ok": commit_ok, "cipher_hash_sha3_256": chash,
}

# ------------------------------------------------------------------ 4. attack checks
def rejected(fn):
    try:
        fn(); return False
    except ValueError:
        return True

att = {}
att["wrong_key"] = np.mean([rejected(lambda: ic.decrypt_image(blob, os.urandom(32))) for _ in range(a.trials)])
def flip(buf, lo, hi):
    b = bytearray(buf); i = int(rng.integers(lo, hi)); b[i] ^= 1 << int(rng.integers(0, 8)); return bytes(b)
body_lo, body_hi = ic.HEADER_LEN, len(blob) - 32
att["ciphertext_bitflip"] = np.mean([rejected(lambda: ic.decrypt_image(flip(blob, body_lo, body_hi), dek)) for _ in range(a.trials)])
att["nonce_bitflip"] = np.mean([rejected(lambda: ic.decrypt_image(flip(blob, ic.HEADER_LEN - 16, ic.HEADER_LEN), dek)) for _ in range(a.trials)])
att["header_bitflip"] = np.mean([rejected(lambda: ic.decrypt_image(flip(blob, 5, 14), dek)) for _ in range(a.trials)])
att["tag_bitflip"] = np.mean([rejected(lambda: ic.decrypt_image(flip(blob, len(blob) - 32, len(blob)), dek)) for _ in range(a.trials)])
# a flipped KEM ciphertext must give a different (implicitly rejected) shared key
def kem_flip():
    b = bytearray(kct); b[int(rng.integers(0, len(b)))] ^= 1 << int(rng.integers(0, 8))
    return ic.unwrap_secret(sk, bytes(b), wrapped) != secret
att["kem_ct_bitflip_gives_wrong_secret"] = np.mean([kem_flip() for _ in range(min(a.trials, 100))])
stats["attack_rejection_rates"] = {k: float(v) for k, v in att.items()}
for k, v in att.items():
    print(f"  attack {k:36s} detected/changed: {v*100:.1f}%")

json.dump(stats, open(os.path.join(a.out, "single_image_results.json"), "w"), indent=2, default=float)
Image.fromarray(cipher).save(os.path.join(a.out, "encrypted_view.png"))
Image.fromarray(rec).save(os.path.join(a.out, "decrypted.png"))
open(os.path.join(a.out, "encrypted_blob.bin"), "wb").write(blob)

# ------------------------------------------------------------------ 5. figure
fig, ax = plt.subplots(2, 4, figsize=(13, 6.2), gridspec_kw=dict(height_ratios=[1.3, 1]))
for i, (t, im) in enumerate([("Original", img), ("Encrypted (ciphertext as pixels)", cipher), ("Decrypted", rec)]):
    ax[0, i].imshow(im); ax[0, i].set_title(t); ax[0, i].axis("off")
ax[0, 3].axis("off")
ax[0, 3].text(0, 0.95, "\n".join([
    f"Entropy: {stats['entropy_plain']:.3f} → {stats['entropy_cipher']:.4f}",
    f"χ²: {stats['chi2_plain']:.3g} → {stats['chi2_cipher']:.1f} (crit. 293.25)",
    f"Corr H/V/D plain: {cp['cH']:.3f}/{cp['cV']:.3f}/{cp['cD']:.3f}",
    f"Corr H/V/D cipher: {cc['cH']:+.4f}/{cc['cV']:+.4f}/{cc['cD']:+.4f}",
    f"NPCR/UACI (fresh key): {npcr_f:.4f}/{uaci_f:.4f}",
    f"NPCR (same key+nonce): {npcr_s:.4f}",
    f"Lossless: {lossless}   Commitment ok: {commit_ok}",
    f"Encrypt {t_enc*1e3:.2f} ms, decrypt {t_dec*1e3:.2f} ms",
    f"Wrap {t_wrap*1e3:.2f} ms, unwrap {t_unwrap*1e3:.2f} ms"]), va="top", fontsize=10, family="monospace")
for i, (t, im) in enumerate([("Histogram, original (R)", img), ("Histogram, cipher (R)", cipher)]):
    ax[1, i].hist(im[..., 0].ravel(), bins=256, range=(0, 255), color="#3b6ea5" if i == 0 else "#b5472b"); ax[1, i].set_title(t)
x = img[pairs["H"][0], pairs["H"][1], 0][:3000]; y = img[pairs["H"][0], pairs["H"][1] + 1, 0][:3000]
ax[1, 2].scatter(x, y, s=2, alpha=.4, color="#3b6ea5"); ax[1, 2].set_title("Adjacent pixels, original")
xc = cipher[pairs["H"][0], pairs["H"][1], 0][:3000]; yc = cipher[pairs["H"][0], pairs["H"][1] + 1, 0][:3000]
ax[1, 3].scatter(xc, yc, s=2, alpha=.4, color="#b5472b"); ax[1, 3].set_title("Adjacent pixels, cipher")
for k in (2, 3):
    ax[1, k].set_xlim(0, 255); ax[1, k].set_ylim(0, 255)
fig.tight_layout(); fig.savefig(os.path.join(a.out, "single_image_analysis.png"), dpi=200); plt.close(fig)
print(f"Saved results to {a.out}/")
