"""Small helpers shared by every stage (device choice, image listing, default weight paths)."""
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
WEIGHTS_DIR = REPO_ROOT / "weights"

WEAPON_WEIGHTS = WEIGHTS_DIR / "weapon_detector.pt"
UNIFIED_WEIGHTS = WEIGHTS_DIR / "unified_detector.pt"
SINET_WEIGHTS = WEIGHTS_DIR / "camo_human_sinet_v2.pth"
SINET_CODE_DIR = REPO_ROOT / "camouflage_segmentation" / "sinet_v2"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Class ids used by the Unified Detection model
WEAPON, CAMO_HUMAN = 0, 1


def add_repo_to_path():
    """Lets scripts inside a stage folder import `common` and the other stages."""
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def pick_device(force_cpu=False):
    """cuda -> Apple GPU (mps) -> cpu."""
    import torch
    if force_cpu:
        return "cpu"
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def list_images(path):
    """A single image file, or every image inside a folder (sorted, hidden files skipped)."""
    path = Path(path)
    if path.is_file():
        return [path]
    files = [p for p in sorted(path.iterdir())
             if p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith(".")]
    if not files:
        raise FileNotFoundError(f"No images found in {path}")
    return files


def require(path, hint):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. {hint}")
    return str(path)
