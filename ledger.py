"""
ledger.py - Minimal proof-of-work blockchain for encrypted-image provenance and
key distribution, with post-quantum (hash-based Lamport) transaction signatures.

On-chain (public, small):   KEM public keys, ciphertext hashes, plaintext commitments,
                            lattice-wrapped image keys (per recipient), ownership.
Off-chain (storage / IPFS): the encrypted image blob itself.

Transaction types
    ENROLL    publish my lattice KEM public key          (PKI on the chain)
    REGISTER  register an encrypted image + wrap its key for myself
    GRANT     wrap the image key for another enrolled user

Signatures: Lamport one-time signatures (SHA3-256). Every transaction commits to the
hash of the NEXT one-time public key, so an identity can sign many transactions and a
replayed/duplicated signature is rejected (key already consumed).
"""
import hashlib
import json
import os
import time
from copy import deepcopy

import lattice_kem as kem


def sha3(b: bytes) -> bytes:
    return hashlib.sha3_256(b).digest()


def canon(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(",", ":")).encode()


# ===================================================================== Lamport
def _commit(leaves) -> str:
    return sha3(b"".join(l0 + l1 for l0, l1 in leaves)).hex()


def lamport_commitment(msg_hash: bytes, sig) -> str:
    """Recompute the one-time public-key commitment implied by (msg, signature)."""
    if len(sig) != 256:
        raise ValueError("bad signature length")
    leaves = []
    for i, (rev, other) in enumerate(sig):
        bit = (msg_hash[i // 8] >> (7 - i % 8)) & 1
        leaf, other = sha3(bytes.fromhex(rev)), bytes.fromhex(other)
        leaves.append((leaf, other) if bit == 0 else (other, leaf))
    return _commit(leaves)


class Wallet:
    """Deterministic hash-based key chain. owner_id = commitment of key #0."""

    def __init__(self, seed: bytes = None, counter: int = 0):
        self.seed = seed or os.urandom(32)
        self.counter = counter
        self.owner_id = self._commitment(0)

    def _sk(self, n):
        return [[hashlib.shake_256(self.seed + n.to_bytes(4, "big") + i.to_bytes(2, "big") + bytes([b])).digest(32)
                 for b in (0, 1)] for i in range(256)]

    def _commitment(self, n) -> str:
        return _commit([(sha3(a), sha3(b)) for a, b in self._sk(n)])

    def make_tx(self, tx_type: str, payload: dict) -> dict:
        body = {"type": tx_type, "owner": self.owner_id, "payload": payload,
                "nonce": self.counter, "next_commit": self._commitment(self.counter + 1)}
        msg = sha3(canon(body))
        sk = self._sk(self.counter)
        sig = []
        for i in range(256):
            bit = (msg[i // 8] >> (7 - i % 8)) & 1
            sig.append([sk[i][bit].hex(), sha3(sk[i][1 - bit]).hex()])
        self.counter += 1
        return {**body, "sig": sig}


# ===================================================================== state
def _is_hex(s, nbytes=None):
    try:
        b = bytes.fromhex(s)
    except (ValueError, TypeError):
        return False
    return nbytes is None or len(b) == nbytes


class State:
    """World state derived by replaying transactions."""

    def __init__(self):
        self.next_key = {}      # owner_id -> expected commitment of next signing key
        self.kem_pks = {}       # owner_id -> kem public key (hex)
        self.images = {}        # cipher_hash -> {owner, plain_commit, shape, grants{owner_id: {...}}}

    def apply(self, tx: dict):
        body = {k: tx[k] for k in ("type", "owner", "payload", "nonce", "next_commit")}
        owner = tx["owner"]
        expected = self.next_key.get(owner, owner)
        if lamport_commitment(sha3(canon(body)), tx["sig"]) != expected:
            raise ValueError("invalid signature (forged, or one-time key already used)")
        p = tx["payload"]
        t = tx["type"]
        if t == "ENROLL":
            if owner in self.kem_pks:
                raise ValueError("already enrolled")
            if not _is_hex(p.get("kem_pk"), kem.PK_BYTES):
                raise ValueError("malformed KEM public key")
            self.kem_pks[owner] = p["kem_pk"]
        elif t == "REGISTER":
            if owner not in self.kem_pks:
                raise ValueError("owner must ENROLL first")
            if not (_is_hex(p.get("cipher_hash"), 32) and _is_hex(p.get("plain_commit"), 32)):
                raise ValueError("malformed hashes")
            if p["cipher_hash"] in self.images:
                raise ValueError("image already registered (first registration wins)")
            g = p["grant"]
            if not (_is_hex(g["kem_ct"], kem.CT_BYTES) and _is_hex(g["wrapped"])):
                raise ValueError("malformed grant")
            self.images[p["cipher_hash"]] = {"owner": owner, "plain_commit": p["plain_commit"],
                                             "shape": p["shape"], "grants": {owner: g}}
        elif t == "GRANT":
            img = self.images.get(p.get("cipher_hash"))
            if img is None:
                raise ValueError("unknown image")
            if img["owner"] != owner:
                raise ValueError("only the image owner may grant access")
            if p["to"] not in self.kem_pks:
                raise ValueError("recipient not enrolled")
            if not (_is_hex(p["kem_ct"], kem.CT_BYTES) and _is_hex(p["wrapped"])):
                raise ValueError("malformed grant")
            img["grants"][p["to"]] = {"kem_ct": p["kem_ct"], "wrapped": p["wrapped"]}
        else:
            raise ValueError(f"unknown tx type {t}")
        self.next_key[owner] = tx["next_commit"]


# ===================================================================== chain
def merkle_root(txs) -> str:
    layer = [sha3(canon(t)) for t in txs] or [sha3(b"")]
    while len(layer) > 1:
        if len(layer) % 2:
            layer.append(layer[-1])
        layer = [sha3(layer[i] + layer[i + 1]) for i in range(0, len(layer), 2)]
    return layer[0].hex()


def block_hash(b: dict) -> str:
    hdr = {k: b[k] for k in ("index", "prev_hash", "timestamp", "merkle_root", "difficulty", "nonce")}
    return sha3(canon(hdr)).hex()


def meets_pow(h: str, difficulty: int) -> bool:
    return int(h, 16) >> (256 - difficulty) == 0


class Ledger:
    def __init__(self, difficulty: int = 12):
        self.difficulty = difficulty
        self.pending = []
        self.state = State()            # optimistic state (includes pending txs)
        g = {"index": 0, "prev_hash": "0" * 64, "timestamp": 0, "merkle_root": merkle_root([]),
             "difficulty": 0, "nonce": 0, "txs": []}
        g["hash"] = block_hash(g)
        self.chain = [g]

    def submit(self, tx: dict):
        """Validate against the current state, then queue. Raises ValueError if invalid."""
        # State.apply performs every check before it mutates anything, so it is atomic:
        # a rejected transaction leaves the state untouched (no deep copy needed).
        self.state.apply(tx)
        self.pending.append(tx)

    def mine(self) -> dict:
        blk = {"index": len(self.chain), "prev_hash": self.chain[-1]["hash"],
               "timestamp": int(time.time()), "merkle_root": merkle_root(self.pending),
               "difficulty": self.difficulty, "nonce": 0, "txs": self.pending}
        while not meets_pow(block_hash(blk), self.difficulty):
            blk["nonce"] += 1
        blk["hash"] = block_hash(blk)
        self.chain.append(blk)
        self.pending = []
        return blk

    def validate(self):
        """Independent full audit: replay the whole chain. Returns (ok, reason)."""
        st = State()
        for i, b in enumerate(self.chain):
            if i == 0:
                continue
            prev = self.chain[i - 1]
            if b["prev_hash"] != prev["hash"]:
                return False, f"block {i}: broken hash link"
            if block_hash(b) != b["hash"]:
                return False, f"block {i}: header hash mismatch"
            if not meets_pow(b["hash"], b["difficulty"]):
                return False, f"block {i}: insufficient proof-of-work"
            if merkle_root(b["txs"]) != b["merkle_root"]:
                return False, f"block {i}: Merkle root mismatch (transactions altered)"
            for tx in b["txs"]:
                try:
                    st.apply(tx)
                except Exception as e:
                    return False, f"block {i}: invalid transaction ({e})"
        return True, "ok"

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.chain, f)

    def size_bytes(self):
        return len(json.dumps(self.chain))
