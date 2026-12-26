#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tâm 0 · Verify the ML-DSA-65 signature of this release.

Run from the repository root:

    python3 signature/verify_signature.py

What it checks:
  1. The public key signature/an-ky-cong-khai.pem is an ML-DSA-65 public key and
     its SHA-256 fingerprint (over the DER SubjectPublicKeyInfo) starts with
     d9bada684975aa6a — the Tâm 0 signing key of Phương Anh (@anhttp8).
  2. Every file listed in signature/SHA256SUMS.txt still matches its SHA-256,
     and the list covers exactly the 16 release files.
  3. signature/SHA256SUMS.txt.sig is a valid ML-DSA-65 signature over the exact
     bytes of signature/SHA256SUMS.txt (no normalization, trailing newline kept).

Requires OpenSSL 3.5 or newer (ML-DSA support). Exit code 0 = all checks pass.
Equivalent manual commands:

    sha256sum -c signature/SHA256SUMS.txt
    openssl pkeyutl -verify -pubin -inkey signature/an-ky-cong-khai.pem \\
        -rawin -in signature/SHA256SUMS.txt -sigfile signature/SHA256SUMS.txt.sig
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUMS = HERE / "SHA256SUMS.txt"
SIG = HERE / "SHA256SUMS.txt.sig"
PUB = HERE / "an-ky-cong-khai.pem"
EXPECTED_FP_PREFIX = "d9bada684975aa6a"
EXPECTED_COUNT = 16


def run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True)


def main() -> int:
    ok = True

    # 1. Public key type and fingerprint
    info = run(["openssl", "pkey", "-pubin", "-in", str(PUB), "-noout", "-text"])
    der = run(["openssl", "pkey", "-pubin", "-in", str(PUB), "-outform", "DER"])
    if info.returncode != 0 or der.returncode != 0:
        print("FAIL public key: cannot read", PUB.name, "as a public key")
        return 1
    alg = info.stdout.decode("utf-8", "replace").splitlines()[0].strip()
    fp = hashlib.sha256(der.stdout).hexdigest()
    if not alg.startswith("ML-DSA-65") or not fp.startswith(EXPECTED_FP_PREFIX):
        print(f"FAIL public key: {alg}, fingerprint {fp}")
        ok = False
    else:
        print(f"OK   public key: {alg}, SHA-256 fingerprint {fp}")

    # 2. File checksums
    lines = [l for l in SUMS.read_text(encoding="utf-8").splitlines() if l.strip()]
    chk = run(["sha256sum", "-c", "--quiet", str(SUMS.relative_to(ROOT))] if ROOT == Path.cwd()
              else ["sha256sum", "-c", "--quiet", str(SUMS)])
    if len(lines) != EXPECTED_COUNT or chk.returncode != 0:
        print(f"FAIL checksums: {len(lines)} entries listed (expected {EXPECTED_COUNT})")
        sys.stdout.write(chk.stdout.decode() + chk.stderr.decode())
        ok = False
    else:
        print(f"OK   checksums: {len(lines)}/{EXPECTED_COUNT} files match SHA256SUMS.txt")

    # 3. ML-DSA-65 signature over the exact bytes of SHA256SUMS.txt
    ver = run(["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", str(PUB),
               "-rawin", "-in", str(SUMS), "-sigfile", str(SIG)])
    if ver.returncode == 0 and b"Verified Successfully" in ver.stdout:
        print("OK   ML-DSA-65 signature: Signature Verified Successfully")
    else:
        print("FAIL ML-DSA-65 signature:", (ver.stdout + ver.stderr).decode("utf-8", "replace").strip())
        ok = False

    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
