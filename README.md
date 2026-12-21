# Lattice-based hybrid image security with a post-quantum ledger - code package

Install: `pip install -r requirements.txt` (Python 3.9+). Run any program from any folder.

| Program | Purpose | Example |
|---|---|---|
| `p1_single_image.py` | Proposed system on ONE image: encrypt, wrap key, commit, decrypt, verify; entropy, chi-square, correlation, NPCR/UACI, timing, attack checks; figure + JSON | `python p1_single_image.py --image photo.jpg` |
| `p2_comparative_analysis.py` | Proposed vs AES-256-GCM, ChaCha20-Poly1305, AES-256-ECB, logistic-map chaotic cipher: metric table, visual grid, speed vs size, tamper detection | `python p2_comparative_analysis.py --images a.jpg b.png` |
| `p3_dataset_analysis.py` | Whole-dataset analysis (per image, per method, per dataset, per class; distributions) | `python p3_dataset_analysis.py --dataset Wonders=/data/wonders Brain=/data/brain --dedupe --workers 2` (add `--limit 200` for a quick run) |
| `p4_implementation_lightweight_pq.py` | End-to-end ledger implementation (enroll, register, grant, retrieve, audit, attacks) + lightweight analysis (bulk speed, KEM and signature costs) + post-quantum analysis (core-SVP, Shor/Grover/BHT, signature size cost) | `python p4_implementation_lightweight_pq.py --images /data/wonders --n 20` |

Core modules: `lattice_kem.py` (Module-LWE KEM, Kyber-512-shaped, Fujisaki-Okamoto, NumPy),
`image_crypto.py` (SHAKE-256 stream cipher + HMAC-SHA3-256, key wrap, commitment, metrics),
`ledger.py` (proof-of-work ledger, Lamport one-time signatures with key chaining, Merkle roots),
`common.py` (image loading, baseline ciphers, metric evaluation).

Dataset layout: the class label is the name of each image's parent folder
(for example `wonders/pyramids_of_giza/xx.jpg`, `brain/yes/Y1.jpg`). `--dedupe` drops byte-identical files.

Every program writes CSV/JSON tables and PNG figures to its `--out` folder (defaults `out_single`,
`out_compare`, `out_dataset`, `out_system`).

Notes and limits
- The KEM is a Kyber-512-shaped research implementation, not a validated FIPS 203 module; use ML-KEM from a vetted library in production.
- Pure-Python ML-KEM/ML-DSA timings are not comparable with OpenSSL timings (RSA, X25519, Ed25519, AES, ChaCha20).
- The first chaotic-cipher call includes numba compilation time; the program-2 speed test repeats calls and reports medians.
- Chi-square pass rates of an ideal cipher are about 95% (5% critical value 293.25), not 100%.
- Core-SVP bits and Grover/BHT costs are analytical estimates, not measurements; SLH-DSA sizes are from FIPS 205.
- The ledger is a single-node proof-of-work chain; Lamport keys are one-time, so persist the wallet counter safely.
