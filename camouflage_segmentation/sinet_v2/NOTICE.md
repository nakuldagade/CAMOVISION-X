# Third-party code: SINet-V2

The files in `lib/` are the SINet-V2 network (Res2Net-50 backbone, neighbour connection decoder,
group-reversal attention) from the official implementation
<https://github.com/GewelsJI/SINet-V2>, released under the Apache License 2.0 (see `LICENSE`).

Change made for this repository: a hard-coded absolute weights path in `lib/Res2Net_v1b.py`
was replaced by the `RES2NET_IMAGENET_WEIGHTS` environment variable.
Nothing else was modified.
