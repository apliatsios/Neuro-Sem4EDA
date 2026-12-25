"""Download the HLSFactory design-space data used by configurations E2, E3 and model_mismatch.

Source: github.com/UT-LCA/ML4Accel-Dataset, hls_experiments/data/design_space_v2.csv, commit 766b1c0
(Abi-Karam et al., HLSFactory, MLCAD 2024). The file is not redistributed here; please cite its authors.
"""
import hashlib
import os
import urllib.request

URL = ("https://raw.githubusercontent.com/UT-LCA/ML4Accel-Dataset/766b1c0/"
       "hls_experiments/data/design_space_v2.csv")
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hlsfactory_design_space_v2.csv")
SHA256 = "a49a1b55b86bcb08dd5925255195d1860b85b28354ea7d454de818f681d21534"

if __name__ == "__main__":
    data = urllib.request.urlopen(URL).read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"Checksum mismatch ({digest}); the file differs from the one used in the paper.")
    open(DEST, "wb").write(data)
    print(f"Saved {DEST} ({len(data):,} bytes)")
