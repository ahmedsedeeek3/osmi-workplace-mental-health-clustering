from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path


DOWNLOAD_URL = "https://ndownloader.figshare.com/files/9700786"
EXPECTED_BYTES = 1_104_203
EXPECTED_MD5 = "c437b4256caead205b828243c1b404b9"
EXPECTED_SHA256 = "0bec458b0724cc375a17eb2db0204a9f7a786260441cf702eec210d92bd4ae4d"
ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "data" / "raw" / "osmi_mental_health_2016.csv"


def digest(path: Path, algorithm: str) -> str:
    hasher = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate(path: Path) -> None:
    if path.stat().st_size != EXPECTED_BYTES:
        raise ValueError(
            f"Size mismatch: expected {EXPECTED_BYTES}, got {path.stat().st_size}"
        )
    actual_md5 = digest(path, "md5")
    actual_sha256 = digest(path, "sha256")
    if actual_md5 != EXPECTED_MD5 or actual_sha256 != EXPECTED_SHA256:
        raise ValueError(
            "Checksum mismatch. "
            f"MD5={actual_md5}; SHA-256={actual_sha256}"
        )


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        validate(TARGET)
        print(f"Dataset already present and verified: {TARGET}")
        return

    temporary = TARGET.with_suffix(".download")
    try:
        print(f"Downloading {DOWNLOAD_URL}")
        urllib.request.urlretrieve(DOWNLOAD_URL, temporary)
        validate(temporary)
        temporary.replace(TARGET)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    print(f"Dataset downloaded and verified: {TARGET}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)

