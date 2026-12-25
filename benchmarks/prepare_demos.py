"""Fetch missing dashboard weights without overwriting benchmark reports."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent


def main():
    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    for manifest in ("models.json", "additional.json"):
        for name, entry in json.loads((ROOT / manifest).read_text()).items():
            if entry.get("screen_only"):
                continue
            path = models / name
            if path.exists():
                data = path.read_bytes()
            else:
                with urlopen(entry["source"], timeout=180) as response:
                    data = response.read(100 * 1024**2 + 1)
            if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise ValueError(f"Checksum mismatch for {name}")
            if not path.exists():
                path.write_bytes(data)
            print("Verified", name)


if __name__ == "__main__":
    main()
