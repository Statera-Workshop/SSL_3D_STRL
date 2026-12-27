# SSL_3D_STRL

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `representation.feature_embedding` |
| Learning paradigm (method) | self_supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 4/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 4).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | KITTI object LiDAR crops (1024 points) |
| Verdict | **pass** - converged, above the random-weight reference |
| Metric | linear probe balanced accuracy (5 KITTI object classes) = **0.9063** (reference: chance / trivial baseline = 0.8999) |
| Training loss, first 10 % → last 10 % | 0.50631 → 0.18272 |
| Compute | 1.307 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)

## Notes

STRL (Huang et al. 2021): BYOL between two views of one object. Workshop: synthetic views only (rotation, scale, jitter, crop, cut-out); the paper's temporal pairs are not available for these crops; 40000 steps, batch 128, 7569 train objects; peak VRAM 7.0 GiB; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/ptssl_obj.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/ptssl_obj.py --model strl
python - <<'EOF'
import json; print(json.load(open("runs/pt4_strl/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
