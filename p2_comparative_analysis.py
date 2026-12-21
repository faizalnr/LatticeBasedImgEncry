"""Program 2 - comparative analysis: proposed cipher vs AES-256-GCM, ChaCha20-Poly1305,
AES-256-ECB and a logistic-map chaotic cipher, on one or a few images.

    python p2_comparative_analysis.py --images a.jpg b.png [--out out_compare]

Outputs: comparison table (CSV), visual grid, speed-vs-size plot, tamper-detection table.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))   # run from any folder
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from common import METHODS, COLORS, load_rgb, evaluate_methods
import time

ap = argparse.ArgumentParser()
ap.add_argument("--images", nargs="+", required=True)
ap.add_argument("--out", default="out_compare")
ap.add_argument("--repeat", type=int, default=5, help="timing repetitions (median is reported)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

# ---------------------------------------------------------------- 1. metric table
rows, keep = [], {}
for p in a.images:
    img = load_rgb(p)
    res = evaluate_methods(img, p, keep=(p == a.images[0]))
    for r in res:
        if "view" in r:
            keep[r["method"]] = (r.pop("view"), r.pop("decrypted", None))
        rows.append(dict(image=os.path.basename(p), size=f"{img.shape[1]}x{img.shape[0]}", **r))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(a.out, "comparison_per_image.csv"), index=False)
summary = df.groupby("method", sort=False).mean(numeric_only=True).round(4)
summary.to_csv(os.path.join(a.out, "comparison_summary.csv"))
print(summary[["entropy", "chi2", "cH", "cV", "cD", "npcr_fresh", "uaci_fresh", "npcr_fixed", "t_enc_ms", "t_dec_ms", "overhead_B"]].to_string())
assert df[df.method != "Plain"].roundtrip_ok.all(), "a method failed to decrypt losslessly"

# ---------------------------------------------------------------- 2. visual grid (first image)
names = ["Plain"] + [m.name for m in METHODS]
fig, ax = plt.subplots(2, 6, figsize=(16, 5.6))
for i, nme in enumerate(names):
    v = keep[nme][0]
    ax[0, i].imshow(v); ax[0, i].set_title(nme, fontsize=9); ax[0, i].axis("off")
    ax[1, i].hist(v[..., 0].ravel(), bins=256, range=(0, 255), color=COLORS[nme])
    ax[1, i].set_xlim(0, 255); ax[1, i].set_yticks([])
fig.suptitle(f"{os.path.basename(a.images[0])}: ciphertext view (top) and red-channel histogram (bottom)")
fig.tight_layout(); fig.savefig(os.path.join(a.out, "visual_comparison.png"), dpi=180); plt.close(fig)

# ---------------------------------------------------------------- 3. speed vs image size
base = load_rgb(a.images[0])
sizes = [64, 128, 256, 512, 1024]
sp = []
for s in sizes:
    im = np.array(Image.fromarray(base).resize((s, s)))
    for m in METHODS:
        te, td = [], []
        for _ in range(a.repeat):
            k = m.keygen()
            t0 = time.perf_counter(); ct = m.enc(im, k); te.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); m.dec(ct, k, im.shape); td.append(time.perf_counter() - t0)
        sp.append(dict(method=m.name, side=s, MB=im.nbytes / 1e6, enc_ms=np.median(te) * 1e3, dec_ms=np.median(td) * 1e3,
                       enc_MBps=im.nbytes / 1e6 / np.median(te)))
sp = pd.DataFrame(sp); sp.to_csv(os.path.join(a.out, "speed_vs_size.csv"), index=False)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for m in METHODS:
    d = sp[sp.method == m.name]
    ax[0].plot(d.MB, d.enc_ms, "o-", color=COLORS[m.name], label=m.name)
    ax[1].plot(d.MB, d.enc_MBps, "o-", color=COLORS[m.name], label=m.name)
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("Raw image size (MB)"); ax[0].set_ylabel("Encryption time (ms)")
ax[1].set_xscale("log"); ax[1].set_xlabel("Raw image size (MB)"); ax[1].set_ylabel("Throughput (MB/s)"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(a.out, "speed_vs_size.png"), dpi=180); plt.close(fig)

# ---------------------------------------------------------------- 4. tamper detection
img = base
tam = []
for m in METHODS:
    k = m.keygen(); ct = m.enc(img, k)
    detected = changed = 0
    rng = np.random.default_rng(1)
    for _ in range(100):
        if isinstance(ct, np.ndarray):
            bad = ct.copy(); bad[int(rng.integers(0, bad.size))] ^= 1
        else:
            b = bytearray(ct); b[int(rng.integers(0, len(b) - 40))] ^= 1; bad = bytes(b)
        try:
            out = m.dec(bad, k, img.shape)
            changed += int(not np.array_equal(out, img))            # accepted silently (maybe corrupted)
        except Exception:
            detected += 1
    tam.append(dict(method=m.name, tamper_detected_pct=detected, silently_accepted_pct=changed))
tam = pd.DataFrame(tam); tam.to_csv(os.path.join(a.out, "tamper_detection.csv"), index=False)
print("\nTamper test (100 single-bit flips of the ciphertext):"); print(tam.to_string(index=False))

# ---------------------------------------------------------------- 5. bar chart of key metrics
m_df = summary.loc[[n for n in names if n != "Plain"]]
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
for axx, col, ttl in zip(ax, ["entropy", "chi2", "npcr_fixed", "t_enc_ms"],
                         ["Entropy (ideal 8)", "Chi-square (<293.25)", "NPCR, same key (%)", "Encryption time (ms)"]):
    axx.bar(range(len(m_df)), m_df[col], color=[COLORS[n] for n in m_df.index]); axx.set_title(ttl, fontsize=10)
    axx.set_xticks(range(len(m_df))); axx.set_xticklabels([n.split(" ")[0] for n in m_df.index], rotation=30, ha="right", fontsize=8)
    if col in ("chi2", "t_enc_ms"): axx.set_yscale("log")
fig.tight_layout(); fig.savefig(os.path.join(a.out, "metric_bars.png"), dpi=180); plt.close(fig)
print(f"Saved results to {a.out}/")
