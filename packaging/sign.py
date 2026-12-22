"""The key that signs releases. It is in data/release_key.txt, never in git, never printed.

    python packaging/sign.py --new-key      once; prints the public key for PUBLIC_KEY in packflow/update.py

Keep a copy of the file on a USB stick: without it the installed programs refuse every new version.
"""
from __future__ import annotations

import hashlib
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).absolute().parent.parent
sys.path.insert(0, str(ROOT))
from packflow.update import BASE, ORDER, challenge, times, to_bytes  # noqa: E402

KEY = ROOT / "data/release_key.txt"


def public_key(key: bytes) -> bytes:
    return to_bytes(times(_split(key)[0], BASE))


def sign(key: bytes, message: bytes) -> bytes:
    number, prefix = _split(key)
    nonce = challenge(prefix, message)
    r = to_bytes(times(nonce, BASE))
    return r + ((nonce + challenge(r, public_key(key), message) * number) % ORDER).to_bytes(32, "little")


def read_key() -> bytes:
    return bytes.fromhex(KEY.read_text("ascii"))


def _split(key: bytes) -> tuple[int, bytes]:
    digest = hashlib.sha512(key).digest()
    return int.from_bytes(digest[:32], "little") & ~7 & (1 << 254) - 1 | 1 << 254, digest[32:]


if __name__ == "__main__":
    if sys.argv[1:] != ["--new-key"]:
        sys.exit(__doc__)
    with open(KEY, "x", encoding="ascii") as file:      # never overwrites a key
        file.write(secrets.token_bytes(32).hex())
    print(public_key(read_key()).hex())
