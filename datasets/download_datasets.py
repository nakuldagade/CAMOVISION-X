"""Download every dataset CamoVisionX uses into a fixed folder layout under datasets/raw/.

API keys you need (set them as environment variables, never commit them):
  ROBOFLOW_API_KEY            free key from https://app.roboflow.com/settings/api   (3 Roboflow datasets)
  KAGGLE_USERNAME, KAGGLE_KEY or ~/.kaggle/kaggle.json   https://www.kaggle.com/settings -> "Create New Token"
  HF_TOKEN                    optional, only if Hugging Face asks for it (MoCH is public)

    python datasets/download_datasets.py                 # everything
    python datasets/download_datasets.py --only moch acd1k
"""
import argparse
import os
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parent / "raw"

# name -> how to get it. Source links and licences are listed in datasets/README.md.
ROBOFLOW = {
    "roboflow_weapon_v16": dict(workspace="yolov7test-u13vc", project="weapon-detection-m7qso", version=16),
    "edi_weapon": dict(workspace="edi-detection", project="weapon-yolo8", version=1),
    # TODO: the version used for training is not recorded in the project files.
    # None = download the newest version and print which one it was.
    "camo_people": dict(workspace="smoke-cgloa", project="camo_people", version=None),
}
KAGGLE = {
    "military_personnel": "ivanomelchenkoim11/military-personnel-dataset-dataset",
    "acd1k": "aalihhiader/military-camouflage-soldiers-dataset-mcs1k",
    "military_assets": "rawsi18/military-assets-dataset-12-classes-yolo8-format",
}
HUGGINGFACE = {"moch": "zifanyu/MoCH"}


def need_env(name, how):
    if not os.environ.get(name):
        sys.exit(f"Missing {name}. {how}")
    return os.environ[name]


def get_roboflow(name, cfg):
    from roboflow import Roboflow
    rf = Roboflow(api_key=need_env("ROBOFLOW_API_KEY", "Get a free key at https://app.roboflow.com/settings/api"))
    project = rf.workspace(cfg["workspace"]).project(cfg["project"])
    version = cfg["version"]
    if version is None:
        version = max(v.version for v in project.versions())
        print(f"  {name}: no version pinned, using newest = {version}")
    project.version(version).download("yolov8", location=str(RAW / name))


def get_kaggle(name, slug):
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(slug, path=str(RAW / name), unzip=True, quiet=False)


def get_hf(name, repo):
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(RAW / name),
                      token=os.environ.get("HF_TOKEN"))


def main():
    names = list(ROBOFLOW) + list(KAGGLE) + list(HUGGINGFACE)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=names, help="download just these")
    a = ap.parse_args()
    for name in a.only or names:
        if (RAW / name).exists() and any((RAW / name).iterdir()):
            print(f"skip {name} (already in {RAW / name})")
            continue
        print(f"downloading {name} ...")
        (RAW / name).mkdir(parents=True, exist_ok=True)
        if name in ROBOFLOW:
            get_roboflow(name, ROBOFLOW[name])
        elif name in KAGGLE:
            get_kaggle(name, KAGGLE[name])
        else:
            get_hf(name, HUGGINGFACE[name])
    print("\nDone. Next: python datasets/build_unified_dataset.py")


if __name__ == "__main__":
    main()
