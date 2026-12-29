from pathlib import Path
import base64
import gzip
import hashlib
import os

root = Path(os.environ["GITHUB_WORKSPACE"])
expected_patch_sha = "182521006dabc891c6196d57c7e2a1c410562cf6f9214091c1d46ce3bb03a247"

parts = []
for i in range(20):
    name = f"c{i:02d}"
    text = (root / "chunks" / f"{name}.txt").read_text()
    lines = text.splitlines()
    body = "".join(line.strip() for line in lines if not line.startswith("#"))
    tag = ""
    for line in lines:
        if line.startswith("# sha256_12:"):
            tag = line.split(":", 1)[1].strip()
    actual = hashlib.sha256(body.encode("ascii")).hexdigest()[:12]
    if tag != actual or len(body) == 0:
        raise SystemExit(f"CHUNK_HASH_MISMATCH {name} expected={tag} got={actual}")
    parts.append(body)

compressed = base64.b64decode("".join(parts).encode("ascii"))
patch_bytes = gzip.decompress(compressed)
digest = hashlib.sha256(patch_bytes).hexdigest()
print("assembled patch sha256:", digest)
assert digest == expected_patch_sha, f"PATCH_SHA_MISMATCH: {digest}"
(root / "motion-mac.patch").write_bytes(patch_bytes)
print("Patch verified and written to", root / "motion-mac.patch")
