"""Acquire official benchmark datasets and record immutable raw provenance."""

import hashlib
import json
import os
from pathlib import Path
import requests

RAW_DIR = Path("data/raw/benchmarks")
RAW_DIR.mkdir(parents=True, exist_ok=True)

SOURCES = {
    "hotpotqa": {
        "name": "HotpotQA",
        "split": "dev_distractor",
        "version": "v1.0",
        "official_source": "hotpotqa/hotpot_qa (Hugging Face Datasets / Yang et al. EMNLP 2018)",
        "url": "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet",
        "filename": "hotpotqa/hotpot_dev_distractor_v1.parquet"
    },
    "2wikimultihopqa": {
        "name": "2WikiMultiHopQA",
        "split": "dev",
        "version": "v1.0",
        "official_source": "xanhho/2WikiMultihopQA (Official Author Release / Ho et al. COLING 2020)",
        "url": "https://huggingface.co/datasets/xanhho/2WikiMultihopQA/resolve/main/dev.parquet",
        "filename": "2wikimultihopqa/2wiki_dev_v1.parquet"
    }
}

def acquire():
    provenance = {}
    for key, info in SOURCES.items():
        dest_path = RAW_DIR / info["filename"]
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {info['name']} from {info['url']}...")
        resp = requests.get(info["url"], stream=True, timeout=120)
        resp.raise_for_status()
        hasher = hashlib.sha256()
        total_bytes = 0
        with open(dest_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    hasher.update(chunk)
                    total_bytes += len(chunk)
        sha256 = hasher.hexdigest()
        mb = total_bytes / (1024 * 1024)
        print(f"Downloaded {info['name']}: {mb:.2f} MB | SHA256: {sha256}")
        provenance[key] = {
            "name": info["name"],
            "split": info["split"],
            "version": info["version"],
            "official_source": info["official_source"],
            "source_url": info["url"],
            "local_file": str(dest_path.as_posix()),
            "size_bytes": total_bytes,
            "sha256": sha256
        }

    prov_file = RAW_DIR / "provenance.json"
    with open(prov_file, "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)
    print(f"Provenance successfully written to {prov_file}")

if __name__ == "__main__":
    acquire()
