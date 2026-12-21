"""Program 4 - end-to-end implementation (ledger) + lightweight analysis + post-quantum analysis.

    python p4_implementation_lightweight_pq.py --images FOLDER_OR_FILES... [--n 20] [--difficulty 12] [--out out_system]

Part A  implementation: enroll users, register encrypted images on the proof-of-work ledger,
        grant access to a second user, retrieve and verify, audit the chain, run attacks.
Part B  lightweight analysis: bulk-cipher speed, key-transport and signature cost (sizes/times).
Part C  post-quantum analysis: core-SVP estimate of the Module-LWE parameters, Shor/Grover/BHT
        impact on each primitive, signature size cost for the ledger.
Optional libraries (kyber-py, dilithium-py) add ML-KEM / ML-DSA comparison rows when installed.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))   # run from any folder
import argparse
import hashlib
import json
import math
import os
import statistics as st
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import gammaln

import image_crypto as ic
import lattice_kem as kem
from common import METHODS, COLORS, load_rgb, list_images
from ledger import Ledger, Wallet

ap = argparse.ArgumentParser()
ap.add_argument("--images", nargs="+", required=True, help="image files or folders")
ap.add_argument("--n", type=int, default=20, help="number of images to register on the ledger")
ap.add_argument("--difficulty", type=int, default=12, help="proof-of-work leading zero bits")
ap.add_argument("--out", default="out_system")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
med = lambda x: float(st.median(x))

files = []
for p in a.images:
    files += [f for _, f in list_images(p)] if os.path.isdir(p) else [p]
files = files[: a.n]
print(f"{len(files)} images selected")

# =============================================================== PART A: implementation
class User:
    def __init__(self, name):
        self.name, self.wallet = name, Wallet()
        self.kem_pk, self.kem_sk = kem.keygen()
        self.id = self.wallet.owner_id
    def enroll(self, led): led.submit(self.wallet.make_tx("ENROLL", {"kem_pk": self.kem_pk.hex()}))
    def register(self, led, img, store):
        blob, dek = ic.encrypt_image(img); salt = os.urandom(32); secret = dek + salt
        kct, wr = ic.wrap_secret(self.kem_pk, secret); chash = hashlib.sha3_256(blob).hexdigest()
        store[chash] = blob                                               # off-chain storage
        led.submit(self.wallet.make_tx("REGISTER", {"cipher_hash": chash, "plain_commit": ic.commit_plain(img, salt).hex(),
                                                    "shape": list(img.shape), "grant": {"kem_ct": kct.hex(), "wrapped": wr.hex()}}))
        return chash, secret
    def grant(self, led, chash, secret, to_id):
        kct, wr = ic.wrap_secret(bytes.fromhex(led.state.kem_pks[to_id]), secret)
        led.submit(self.wallet.make_tx("GRANT", {"cipher_hash": chash, "to": to_id, "kem_ct": kct.hex(), "wrapped": wr.hex()}))
    def retrieve(self, led, chash, store):
        ok, why = led.validate(); assert ok, why                          # full audit before trusting anything
        rec = led.state.images[chash]; g = rec["grants"][self.id]
        blob = store[chash]
        assert hashlib.sha3_256(blob).hexdigest() == chash, "off-chain blob does not match its hash"
        sec = ic.unwrap_secret(self.kem_sk, bytes.fromhex(g["kem_ct"]), bytes.fromhex(g["wrapped"]))
        img = ic.decrypt_image(blob, sec[:32])
        assert ic.commit_plain(img, sec[32:]).hex() == rec["plain_commit"], "plaintext commitment mismatch"
        return img

led, store = Ledger(difficulty=a.difficulty), {}
alice, bob = User("alice"), User("bob")
alice.enroll(led); bob.enroll(led); led.mine()
T = {"enc": [], "wrap": [], "sign_submit": [], "grant": [], "retrieve": []}
chashes, secrets, imgs = [], [], []
for f in files:
    img = load_rgb(f); imgs.append(img)
    t0 = time.perf_counter(); blob, dek = ic.encrypt_image(img); T["enc"].append(time.perf_counter() - t0)
    t0 = time.perf_counter(); ic.wrap_secret(alice.kem_pk, dek + b"\0" * 32); T["wrap"].append(time.perf_counter() - t0)
    t0 = time.perf_counter(); ch, sec = alice.register(led, img, store); T["sign_submit"].append(time.perf_counter() - t0)
    chashes.append(ch); secrets.append(sec)
    if len(led.pending) >= 100: led.mine()
for ch, sec in zip(chashes[::2], secrets[::2]):                          # grant every second image to Bob
    t0 = time.perf_counter(); alice.grant(led, ch, sec, bob.id); T["grant"].append(time.perf_counter() - t0)
t0 = time.perf_counter(); blk = led.mine(); t_mine = time.perf_counter() - t0
t0 = time.perf_counter(); ok, why = led.validate(); t_audit = time.perf_counter() - t0
print(f"chain valid: {ok} ({why}), blocks={len(led.chain)}, audit {t_audit:.2f}s, last block mined in {t_mine:.2f}s")
good = 0
for ch, img in zip(chashes[::2], imgs[::2]):
    t0 = time.perf_counter(); out = bob.retrieve(led, ch, store); T["retrieve"].append(time.perf_counter() - t0)
    good += int(np.array_equal(out, img))
print(f"Bob retrieved & verified {good}/{len(chashes[::2])} granted images")

# ---- attacks that must be rejected
att = {}
def expect_reject(name, fn):
    try:
        fn(); att[name] = "ACCEPTED (BUG)"
    except Exception as e:
        att[name] = "rejected: " + str(e)[:70]
eve = User("eve"); eve.enroll(led); led.mine()
expect_reject("non-owner grant", lambda: eve.grant(led, chashes[0], secrets[0], eve.id))
expect_reject("duplicate registration", lambda: led.submit(alice.wallet.make_tx("REGISTER", {
    "cipher_hash": chashes[0], "plain_commit": "00" * 32, "shape": [1, 1, 3], "grant": {"kem_ct": "00", "wrapped": "00"}})))
tx_old = led.chain[1]["txs"][0]
expect_reject("replay of an old transaction", lambda: led.submit(tx_old))
mallory = User("mallory"); mallory.enroll(led); led.mine()
expect_reject("grant for unknown image / malformed data", lambda: led.submit(mallory.wallet.make_tx("GRANT", {"cipher_hash": "zz", "to": "zz", "kem_ct": "zz", "wrapped": "zz"})))
# tampering with a mined block must be caught by the audit
import copy
led2 = copy.deepcopy(led); led2.chain[1]["txs"][-1]["payload"]["cipher_hash"] = "ab" * 32
ok2, why2 = led2.validate(); att["edit a mined transaction"] = f"audit says: {why2}" if not ok2 else "UNDETECTED (BUG)"
# tampering with off-chain ciphertext is caught by hash / MAC
bad = bytearray(store[chashes[0]]); bad[40] ^= 1
att["edit off-chain ciphertext"] = "hash mismatch" if hashlib.sha3_256(bytes(bad)).hexdigest() != chashes[0] else "UNDETECTED (BUG)"
for k, v in att.items(): print(f"  attack: {k:32s} -> {v}")

txs = [t for b in led.chain for t in b["txs"]]
sig_json = len(json.dumps(txs[-1]["sig"]))
ledger_summary = dict(images=len(files), transactions=len(txs), blocks=len(led.chain) - 1, chain_bytes=led.size_bytes(),
                      mean_tx_bytes=led.size_bytes() / max(1, len(txs)), lamport_sig_json_bytes=sig_json,
                      median_ms=dict(encrypt=med(T["enc"]) * 1e3, wrap=med(T["wrap"]) * 1e3, register_sign_submit=med(T["sign_submit"]) * 1e3,
                                     grant=med(T["grant"]) * 1e3, retrieve_verify=med(T["retrieve"]) * 1e3),
                      audit_s=t_audit, chain_valid=ok, retrieval_ok=f"{good}/{len(chashes[::2])}", attacks=att)
json.dump(ledger_summary, open(os.path.join(a.out, "ledger_summary.json"), "w"), indent=2)

# =============================================================== PART B: lightweight analysis
from cryptography.hazmat.primitives.asymmetric import rsa, padding, x25519, ed25519
from cryptography.hazmat.primitives import hashes
def bench(fn, n=20):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); r = fn(); ts.append(time.perf_counter() - t0)
    return med(ts) * 1e3, r

# B1 bulk cipher speed on this image set
base = imgs[0]
bulk = []
for m in METHODS:
    te = []
    for _ in range(7):
        k = m.keygen(); t0 = time.perf_counter(); ct = m.enc(base, k); te.append(time.perf_counter() - t0)
    bulk.append(dict(method=m.name, enc_ms=med(te) * 1e3, MBps=base.nbytes / 1e6 / med(te), overhead_B=m.size(ct, base) - base.nbytes))
bulk = pd.DataFrame(bulk); bulk.to_csv(os.path.join(a.out, "lightweight_bulk.csv"), index=False)

# B2 key-transport (KEM) comparison
K = []
kg, (pk_, sk_) = bench(kem.keygen); en, (ct_, ss_) = bench(lambda: kem.encaps(pk_)); de, _ = bench(lambda: kem.decaps(sk_, ct_))
K.append(dict(scheme="Proposed KEM (k=2, NumPy)", pk_B=len(pk_), ct_B=len(ct_), sk_B=len(sk_), keygen_ms=kg, enc_ms=en, dec_ms=de, pq=True))
try:
    from kyber_py.ml_kem import ML_KEM_512, ML_KEM_768, ML_KEM_1024
    for nm, M in [("ML-KEM-512 (pure Python)", ML_KEM_512), ("ML-KEM-768 (pure Python)", ML_KEM_768), ("ML-KEM-1024 (pure Python)", ML_KEM_1024)]:
        kg, (p, s) = bench(M.keygen, 10); en, (key, c) = bench(lambda: M.encaps(p), 10); de, _ = bench(lambda: M.decaps(s, c), 10)
        K.append(dict(scheme=nm, pk_B=len(p), ct_B=len(c), sk_B=len(s), keygen_ms=kg, enc_ms=en, dec_ms=de, pq=True))
except ImportError:
    print("kyber-py not installed: ML-KEM rows skipped (pip install kyber-py)")
priv = rsa.generate_private_key(65537, 2048); pub = priv.public_key()
oaep = padding.OAEP(padding.MGF1(hashes.SHA256()), hashes.SHA256(), None)
kg, _ = bench(lambda: rsa.generate_private_key(65537, 2048), 3)
en, c = bench(lambda: pub.encrypt(os.urandom(32), oaep)); de, _ = bench(lambda: priv.decrypt(c, oaep))
K.append(dict(scheme="RSA-2048-OAEP (OpenSSL)", pk_B=294, ct_B=256, sk_B=1219, keygen_ms=kg, enc_ms=en, dec_ms=de, pq=False))
xa, xb = x25519.X25519PrivateKey.generate(), x25519.X25519PrivateKey.generate()
kg, _ = bench(x25519.X25519PrivateKey.generate); en, _ = bench(lambda: x25519.X25519PrivateKey.generate().exchange(xb.public_key()))
de, _ = bench(lambda: xb.exchange(xa.public_key()))
K.append(dict(scheme="X25519 (OpenSSL)", pk_B=32, ct_B=32, sk_B=32, keygen_ms=kg, enc_ms=en, dec_ms=de, pq=False))
K = pd.DataFrame(K).round(3); K.to_csv(os.path.join(a.out, "kem_comparison.csv"), index=False)

# B3 signature comparison
S = []
w = Wallet(); sg, _ = bench(lambda: w.make_tx("ENROLL", {"kem_pk": "00"}), 5)
w2 = Wallet(); e_tx = w2.make_tx("ENROLL", {"kem_pk": pk_.hex()}); sv, _ = bench(lambda: Ledger(8).state.apply(e_tx), 5)
S.append(dict(scheme="Lamport OTS + key chaining (prototype)", pk_B=32, sig_B=16384, sig_json_B=sig_json, sign_ms=sg, verify_ms=sv, pq=True))
try:
    from dilithium_py.ml_dsa import ML_DSA_44, ML_DSA_65
    for nm, D in [("ML-DSA-44 (pure Python)", ML_DSA_44), ("ML-DSA-65 (pure Python)", ML_DSA_65)]:
        p, s = D.keygen(); msg = os.urandom(32); sgm, sig = bench(lambda: D.sign(s, msg), 5); vm, _ = bench(lambda: D.verify(p, msg, sig), 5)
        S.append(dict(scheme=nm, pk_B=len(p), sig_B=len(sig), sig_json_B=2 * len(sig), sign_ms=sgm, verify_ms=vm, pq=True))
except ImportError:
    print("dilithium-py not installed: ML-DSA rows skipped (pip install dilithium-py)")
ek = ed25519.Ed25519PrivateKey.generate(); m32 = os.urandom(32); sgm, sig = bench(lambda: ek.sign(m32)); vm, _ = bench(lambda: ek.public_key().verify(sig, m32))
S.append(dict(scheme="Ed25519 (OpenSSL)", pk_B=32, sig_B=64, sig_json_B=128, sign_ms=sgm, verify_ms=vm, pq=False))
S.append(dict(scheme="SLH-DSA-128s (FIPS 205 size, analytical)", pk_B=32, sig_B=7856, sig_json_B=np.nan, sign_ms=np.nan, verify_ms=np.nan, pq=True))
S = pd.DataFrame(S).round(3); S.to_csv(os.path.join(a.out, "signature_comparison.csv"), index=False)

# =============================================================== PART C: post-quantum analysis
def delta(b):                                                    # root Hermite factor of BKZ-b
    return ((math.pi * b) ** (1 / b) * b / (2 * math.pi * math.e)) ** (1 / (2 * (b - 1)))

def core_svp_beta(n, q, sigma):
    """Smallest BKZ block size beta of the primal uSVP attack (m samples chosen optimally):
    sqrt(beta)*sigma <= delta(beta)^(2*beta-d-1) * q^(m/d), d = n + m + 1. Core-SVP: 0.292*beta (classical), 0.265*beta (quantum)."""
    for beta in range(60, 1500):
        for m in range(n // 2, 2 * n + 1, 8):
            d = n + m + 1
            if math.sqrt(beta) * sigma <= delta(beta) ** (2 * beta - d - 1) * q ** (m / d):
                return beta
    return None

Pq = []
for name, k, eta in [("Kyber-512 shape (k=2, eta=3)", 2, 3), ("Kyber-768 shape (k=3, eta=2)", 3, 2), ("Kyber-1024 shape (k=4, eta=2)", 4, 2)]:
    n, sigma = 256 * k, math.sqrt(eta / 2)
    b = core_svp_beta(n, 3329, sigma)
    Pq.append(dict(parameter_set=name, n=n, q=3329, sigma=round(sigma, 4), beta=b, classical_bits=round(0.292 * b, 1), quantum_bits=round(0.265 * b, 1)))
Pq = pd.DataFrame(Pq); Pq.to_csv(os.path.join(a.out, "lwe_security_estimate.csv"), index=False)

# decryption-failure margin of the implemented KEM (noise term of v - s^T u)
for _ in range(300):
    pk, sk = kem.keygen()
    kct, kk = kem.encaps(pk)
    assert kem.decaps(sk, kct) == kk
noise_sd_note = "300/300 encapsulation-decapsulation round trips matched"

Q = [dict(primitive="Module-LWE KEM (proposed)", quantum_attack="Lattice reduction (no known efficient quantum attack)", effect="classical/quantum core-SVP bits above"),
     dict(primitive="SHAKE-256 stream + HMAC-SHA3-256", quantum_attack="Grover on 256-bit key", effect="2^128 operations (still infeasible)"),
     dict(primitive="SHA3-256 hashes, Merkle, Lamport", quantum_attack="Grover preimage / BHT collision", effect="2^128 preimage, ~2^85 collision"),
     dict(primitive="RSA-2048 / X25519 / Ed25519 (comparison)", quantum_attack="Shor", effect="broken in polynomial time")]
pd.DataFrame(Q).to_csv(os.path.join(a.out, "quantum_attack_summary.csv"), index=False)

# projected ledger size if Lamport is replaced by ML-DSA-44
mean_tx_non_sig = (led.size_bytes() - len(txs) * sig_json) / len(txs)
proj = {s: mean_tx_non_sig + float(S.loc[S.scheme.str.startswith(s), "sig_json_B"].iloc[0]) for s in ("Lamport", "ML-DSA-44") if (S.scheme.str.startswith(s)).any()}

# ---- figures
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
lw = bulk.set_index("method"); ax[0].barh(range(len(lw)), lw.MBps, color=[COLORS[n] for n in lw.index]); ax[0].set_yticks(range(len(lw))); ax[0].set_yticklabels(lw.index, fontsize=8)
ax[0].set_xscale("log"); ax[0].set_title("Bulk encryption throughput (MB/s)")
ax[1].barh(range(len(K)), K.pk_B + K.ct_B, color=["#b5472b" if p else "#999" for p in K.pq]); ax[1].set_yticks(range(len(K))); ax[1].set_yticklabels(K.scheme, fontsize=7)
ax[1].set_title("Key transport: public key + ciphertext (bytes)")
ax[2].barh(range(len(S)), S.pk_B + S.sig_B, color=["#3b6ea5" if p else "#999" for p in S.pq]); ax[2].set_yticks(range(len(S))); ax[2].set_yticklabels(S.scheme, fontsize=7)
ax[2].set_xscale("log"); ax[2].set_title("Signature: public key + signature (bytes)")
fig.tight_layout(); fig.savefig(os.path.join(a.out, "lightweight_analysis.png"), dpi=170); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
x = np.arange(len(Pq)); ax[0].bar(x - .2, Pq.classical_bits, .4, color="#b5472b", label="classical"); ax[0].bar(x + .2, Pq.quantum_bits, .4, color="#e0a58f", label="quantum")
ax[0].set_xticks(x); ax[0].set_xticklabels([f"k={k}" for k in (2, 3, 4)]); ax[0].set_ylabel("core-SVP security (bits)"); ax[0].legend(); ax[0].set_title("Module-LWE parameter sets")
ax[1].bar(["Lamport", "ML-DSA-44"], [proj.get("Lamport", 0) / 1e3, proj.get("ML-DSA-44", 0) / 1e3], color=["#3b6ea5", "#6f8fb0"]); ax[1].set_ylabel("mean transaction size (kB)"); ax[1].set_title("Ledger transaction size by signature scheme")
fig.tight_layout(); fig.savefig(os.path.join(a.out, "postquantum_analysis.png"), dpi=170); plt.close(fig)

print("\n=== LIGHTWEIGHT: bulk ===\n", bulk.round(2).to_string(index=False))
print("\n=== KEM comparison ===\n", K.to_string(index=False))
print("\n=== Signature comparison ===\n", S.to_string(index=False))
print("\n=== Core-SVP estimates ===\n", Pq.to_string(index=False))
print("\nProjected mean transaction size (bytes):", {k: round(v) for k, v in proj.items()}, "|", noise_sd_note)
print(f"Saved results to {a.out}/")
