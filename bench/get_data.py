"""Download the two public evaluation datasets and build the test sets used in docs/RESULTS.md (~6 GB).

Usage: python bench/get_data.py && bash bench/reproduce.sh
"""
import subprocess
import sys

from huggingface_hub import hf_hub_download, snapshot_download

snapshot_download("wasitaigeneratedcom/frontier-image-video-bench-2026-10", repo_type="dataset",
                  local_dir="data/wasitai", allow_patterns=["metadata.csv", "images/*", "images_social/*", "README.md"])
for i in (1, 2, 3):
    hf_hub_download("wx0111/Defactify_Image_Dataset", f"data/test-{i:05d}-of-00008.parquet", repo_type="dataset",
                    local_dir="data/ext/Defactify_Image_Dataset")
for cmd in (["bench/make_crop_set.py", "768"], ["bench/make_ext_set.py", "432", "150", "600"],
            ["bench/make_variants.py", "data/wasitai_crop768", "--jpeg", "70"],
            ["bench/make_variants.py", "data/defactify_crop432", "--jpeg", "70"]):
    subprocess.check_call([sys.executable, *cmd])
