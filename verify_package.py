"""verify_package.py — Python standard library only.

Checks every file in this repository (except .git) against MANIFEST.sha256 (byte-for-byte).
Usage: python verify_package.py [--json-only]      exit code 0 = all files match
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    rows = [l.rstrip("\n").split("  ", 1) for l in open(os.path.join(HERE, "MANIFEST.sha256"), encoding="utf-8") if l.strip()]
    listed = {r for _, r in rows}
    bad = [r for h, r in rows if not os.path.exists(os.path.join(HERE, r)) or sha(os.path.join(HERE, r)) != h]
    on_disk = set()
    for dp, dns, fs in os.walk(HERE):
        dns[:] = [d for d in dns if d not in (".git", "__pycache__")]
        on_disk |= {os.path.relpath(os.path.join(dp, f), HERE).replace("\\", "/") for f in fs}
    unlisted = sorted(on_disk - listed - {"MANIFEST.sha256"})
    out = {"files_checked": len(rows), "mismatch_or_missing": bad, "unlisted": unlisted, "pass": not bad and not unlisted}
    print(json.dumps(out, ensure_ascii=False, indent=None if "--json-only" in sys.argv else 1))
    sys.exit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
