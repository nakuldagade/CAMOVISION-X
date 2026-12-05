# Training environment notes

Models were trained on the college GPU cluster (a shared JupyterHub node with an NVIDIA H100 partition).
The final pipeline was then checked on a laptop (Apple Silicon, `mps`, and plain CPU) to confirm it runs on normal hardware.

These are the quirks we hit. They do not affect normal use of the repository.

| Problem | What we did |
|---|---|
| `/dev/shm` was only 64 MB, so DataLoader workers crashed | `workers=0` for YOLO, `num_workers=0` for SINet-V2 |
| `libGL.so.1` missing on the headless node | Installed `opencv-python-headless` only, and removed every other OpenCV variant first |
| Installing `ultralytics` pulled in the normal OpenCV again | `pip install ultralytics --no-deps`, then `opencv-python-headless` |
| User-site packages were not on the path in a fresh kernel | Added the site-packages folder to `sys.path` before importing |
| Sessions can restart, which resets the optimizer, LR schedule and BatchNorm statistics | Every final model was trained in **one uninterrupted run** with `save_period=25` |
| SINet-V2 training script crashed on a hard-coded ImageNet weights path | Patched `imagenet_pretrained=False` and loaded the full official checkpoint instead |
| Short pilot runs | 2–3 epoch pilots before each final run to check the pipeline and time per epoch |

Mac / laptop tips: set `PYTORCH_ENABLE_MPS_FALLBACK=1` (done in `common.py`) so unsupported operations fall back to the CPU.
