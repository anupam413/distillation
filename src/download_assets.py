"""Download the models and dataset into $HF_HOME. Run on the HPC *login* node (needs internet).

    python -m src.download_assets

Compute nodes then load everything from the cache with HF_HUB_OFFLINE=1.
"""
from __future__ import annotations

import os
import sys

from src.prepare_data import DOLLY_FILE, DOLLY_REPO

MODELS = ["meta-llama/Llama-3.2-1B", "meta-llama/Llama-3.2-3B"]


def main() -> None:
    from huggingface_hub import hf_hub_download, snapshot_download, whoami

    print("HF_HOME =", os.environ.get("HF_HOME", "(default ~/.cache/huggingface — set it to scratch!)"))
    try:
        print("Logged in to Hugging Face as:", whoami()["name"])
    except Exception:
        print("Not logged in. Run `hf auth login` (older hub versions: `huggingface-cli login`).")
        sys.exit(1)

    for repo in MODELS:
        print(f"Downloading {repo} ...")
        try:
            # 'original/' holds Meta's raw checkpoint — a duplicate of the HF weights we don't need.
            path = snapshot_download(repo, ignore_patterns=["original/*"])
        except Exception as err:
            print(f"FAILED: {err}")
            print(f"If this is a 401/403 or 'gated repo' error, request access at "
                  f"https://huggingface.co/{repo} and wait for the approval email.")
            sys.exit(1)
        print("  ->", path)

    print(f"Downloading {DOLLY_REPO} ...")
    print("  ->", hf_hub_download(DOLLY_REPO, DOLLY_FILE, repo_type="dataset"))
    print("All assets downloaded.")


if __name__ == "__main__":
    main()
