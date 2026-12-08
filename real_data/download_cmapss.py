"""Download the NASA C-MAPSS turbofan benchmark dataset into data/cmapss/."""
from __future__ import annotations

import os
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "cmapss"
NASA_URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
FALLBACK_REPO = "https://github.com/edwardzjl/CMAPSSData.git"


def download_cmapss(target_dir: Path = DATA_DIR) -> Path:
    """Download CMAPSSData into target_dir, trying NASA URL then GitHub fallback."""
    target_dir.mkdir(parents=True, exist_ok=True)
    fd002 = target_dir / "train_FD002.txt"
    if fd002.exists() and fd002.stat().st_size > 0:
        print(f"Already present: {fd002} ({fd002.stat().st_size} bytes)")
        return target_dir

    zip_path = target_dir / "CMAPSSData.zip"
    try:
        print(f"Attempting download from {NASA_URL} ...")
        req = urllib.request.Request(NASA_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(zip_path, "wb") as out:
            shutil.copyfileobj(resp, out)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)
        zip_path.unlink(missing_ok=True)
        if fd002.exists():
            print(f"Downloaded and extracted to {target_dir}")
            return target_dir
    except Exception as exc:
        print(f"NASA download failed: {exc}")
        zip_path.unlink(missing_ok=True)

    clone_dir = target_dir / "_tmp_repo"
    if clone_dir.exists():
        shutil.rmtree(clone_dir)
    print(f"Attempting fallback clone from {FALLBACK_REPO} ...")
    subprocess.run(
        ["git", "clone", "--depth", "1", FALLBACK_REPO, str(clone_dir)],
        check=True,
    )
    copied = 0
    for src in clone_dir.glob("*.txt"):
        shutil.copy2(src, target_dir / src.name)
        copied += 1
    shutil.rmtree(clone_dir)
    if not fd002.exists():
        raise FileNotFoundError(f"train_FD002.txt not found after cloning ({copied} txt files copied)")
    print(f"Copied {copied} txt files to {target_dir}")
    return target_dir


if __name__ == "__main__":
    out_dir = download_cmapss()
    for p in sorted(out_dir.glob("*.txt")):
        print(f"  {p.name}: {p.stat().st_size:,} bytes")

