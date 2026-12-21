"""Program 3 - dataset-level analysis of the proposed system and the baselines.

    python p3_dataset_analysis.py --dataset NAME=/path/to/folder [NAME2=/path2 ...] \
           [--limit 200] [--workers 2] [--dedupe] [--out out_dataset]

Class label = name of each image's parent directory. For every image: all five methods are
run and measured (see common.evaluate_methods). Aggregates are written per method, per
dataset and per class, with distribution figures.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))   # run from any folder
import argparse
import os
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import image_crypto as ic
import lattice_kem as kem
from common import METHODS, COLORS, load_rgb, list_images, evaluate_methods

PK = SK = None


def init_worker():
    global PK, SK
    PK, SK = kem.keygen()


def process(item):
    import hashlib, time
    ds, label, path = item
    img = load_rgb(path)
    rows = evaluate_methods(img, path)
    base = dict(dataset=ds, label=label, file=os.path.basename(path), H=img.shape[0], W=img.shape[1], MB=img.nbytes / 1e6)
    secret = os.urandom(64)                                      # lattice key wrap for this image
    t0 = time.perf_counter(); kct, wr = ic.wrap_secret(PK, secret); tw = time.perf_counter() - t0
    t0 = time.perf_counter(); ok = ic.unwrap_secret(SK, kct, wr) == secret; tu = time.perf_counter() - t0
    out = []
    for r in rows:
        r = {**base, **r}
        if r["method"] == "Proposed":
            r.update(t_wrap_ms=tw * 1e3, t_unwrap_ms=tu * 1e3, wrap_ok=ok)
        out.append(r)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", required=True, help="NAME=folder")
    ap.add_argument("--limit", type=int, default=0, help="max images per dataset (0 = all); sampled evenly")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dedupe", action="store_true", help="drop byte-identical duplicate files")
    ap.add_argument("--out", default="out_dataset")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    items = []
    for spec in a.dataset:
        name, folder = spec.split("=", 1)
        files = list_images(folder, dedupe=a.dedupe)
        if a.limit and len(files) > a.limit:
            idx = np.linspace(0, len(files) - 1, a.limit).astype(int)
            files = [files[i] for i in idx]
        items += [(name, lab, p) for lab, p in files]
        print(f"{name}: {len(files)} images, {len(set(l for l, _ in files))} classes")

    with Pool(a.workers, initializer=init_worker) as pool:
        rows = [r for res in pool.imap_unordered(process, items, chunksize=4) for r in res]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "per_image_metrics.csv"), index=False)
    enc = df[df.method != "Plain"]
    assert enc.roundtrip_ok.all(), "lossless round trip failed"
    print(f"Images: {df[df.method=='Plain'].shape[0]}; all methods lossless: {bool(enc.roundtrip_ok.all())}")
    print("Wrap/unwrap ok for all:", bool(df[df.method == 'Proposed'].wrap_ok.all()))

    df["abs_cH"], df["abs_cV"], df["abs_cD"] = df.cH.abs(), df.cV.abs(), df.cD.abs()
    df["chi_pass"] = (df.chi2 < 293.25) * 100.0

    def agg(d):
        g = d.groupby("method", sort=False)
        t = g.agg(images=("entropy", "size"), entropy=("entropy", "mean"), entropy_sd=("entropy", "std"), chi_pass_pct=("chi_pass", "mean"),
                  abs_cH=("abs_cH", "mean"), abs_cV=("abs_cV", "mean"), abs_cD=("abs_cD", "mean"),
                  npcr_fresh=("npcr_fresh", "mean"), uaci_fresh=("uaci_fresh", "mean"),
                  npcr_same_key=("npcr_fixed", "mean"), uaci_same_key=("uaci_fixed", "mean"),
                  enc_ms_median=("t_enc_ms", "median"), dec_ms_median=("t_dec_ms", "median"), overhead_B=("overhead_B", "median"))
        mb = d.groupby("method", sort=False).MB.sum(); te = d.groupby("method", sort=False).t_enc_ms.sum() / 1e3
        t["enc_MBps"] = (mb / te).replace([np.inf], np.nan)
        return t.round(4)

    agg(df).to_csv(os.path.join(a.out, "summary_all.csv"))
    print("\n=== ALL IMAGES ===\n", agg(df).T.to_string())
    for ds, d in df.groupby("dataset"):
        agg(d).to_csv(os.path.join(a.out, f"summary_{ds}.csv"))
    pe = df[df.method == "Proposed"]
    pc = pe.groupby(["dataset", "label"]).agg(n=("entropy", "size"), entropy_cipher=("entropy", "mean"), chi_pass_pct=("chi_pass", "mean"),
                                              mean_cH=("cH", "mean"), npcr_fresh=("npcr_fresh", "mean")).round(4)
    pl = df[df.method == "Plain"].groupby(["dataset", "label"]).entropy.mean().rename("entropy_plain").round(3)
    pc = pc.join(pl); pc.to_csv(os.path.join(a.out, "per_class_proposed.csv"))
    print("\n=== PER CLASS (proposed) ===\n", pc.to_string())

    # figures --------------------------------------------------------------
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    plain = df[df.method == "Plain"]
    ax[0, 0].hist(plain.entropy, 40, alpha=.6, color=COLORS["Plain"], label="plain"); ax[0, 0].hist(pe.entropy, 40, alpha=.8, color=COLORS["Proposed"], label="proposed")
    ax[0, 0].set_title("Shannon entropy per image"); ax[0, 0].legend()
    ax[0, 1].hist(pe.chi2, 40, color=COLORS["Proposed"]); ax[0, 1].axvline(293.25, ls="--", c="k"); ax[0, 1].set_title("Chi-square of ciphertexts (dashed: 5% critical value)")
    ax[1, 0].hist(plain.cH, 40, alpha=.6, color=COLORS["Plain"]); ax[1, 0].hist(pe.cH, 40, alpha=.8, color=COLORS["Proposed"]); ax[1, 0].set_title("Horizontal correlation")
    ax[1, 1].hist(pe.npcr_fresh.dropna(), 40, color=COLORS["Proposed"]); ax[1, 1].axvline(99.6094, ls="--", c="k"); ax[1, 1].set_title("NPCR, fresh key (ideal 99.6094%)")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "dataset_distributions.png"), dpi=170); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, max(3.5, 0.3 * len(pc) + 1.5)))
    lab = [f"{d}: {l} (n={n})" for (d, l), n in zip(pc.index, pc.n)]
    y = np.arange(len(pc))
    ax[0].barh(y, pc.entropy_plain, color=COLORS["Plain"], label="plain"); ax[0].barh(y, pc.entropy_cipher, color=COLORS["Proposed"], alpha=.5, label="cipher")
    ax[0].set_yticks(y); ax[0].set_yticklabels(lab, fontsize=7); ax[0].set_xlim(4, 8.1); ax[0].set_title("Entropy by class"); ax[0].legend(fontsize=8)
    ax[1].barh(y, pc.chi_pass_pct, color=COLORS["Proposed"]); ax[1].axvline(95, ls="--", c="k"); ax[1].set_yticks([]); ax[1].set_title("Chi-square pass rate (%), expected ~95")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "per_class.png"), dpi=170); plt.close(fig)
    print(f"Saved results to {a.out}/")
