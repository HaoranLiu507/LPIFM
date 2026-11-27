# LPIFM

**Learned Perceptual Image Fusion Measure**

Official implementation of *Ranking Image Fusion the Way Humans Do: A Learned
Pairwise Preference Measure for Infrared-Visible Fusion Assessment*
([arXiv:2608.01301](https://doi.org/10.48550/arXiv.2608.01301)).

Given an infrared image, a visible image, and two fused candidates, LPIFM
predicts **A better**, **B better**, or **Tie**. It can then combine these
pairwise decisions into a human-aligned ranking of multiple fusion methods.

![Four examples comparing human, LPIFM, and classical metric preferences](assets/fig1.png)

*Figure 1. Human observers and LPIFM agree in all four examples, while several
classical objective metrics prefer the result rejected by humans.*

## At a glance

- **Human preference data:** 6,300 adjudicated comparisons covering 25 methods
  and 21 VIFB scenes.
- **Pairwise performance:** 0.792–0.840 accuracy across four scene/method
  evaluation settings.
- **Ranking performance:** Spearman correlation of 0.941–0.977 with
  human-derived tie-aware Bradley–Terry rankings.
- **Model:** ConvNeXt-V2 Base, 384 × 384 input, with an explicit Tie outcome.

## Release resources

| Resource | Contents | Link |
| --- | --- | --- |
| Paper | Preprint | [arXiv:2608.01301](https://doi.org/10.48550/arXiv.2608.01301) |
| GitHub | Source code and examples | This repository |
| Zenodo | Companion archive (`LPIFM_Zenodo_v1.zip`): weights, labels, configs, objective metrics | [10.5281/zenodo.21823281](https://doi.org/10.5281/zenodo.21823281) |
| Hugging Face | Individual checkpoint files (convenient for inference) | [FengShaner/LPIFM](https://huggingface.co/FengShaner/LPIFM) |

[![arXiv](https://img.shields.io/badge/arXiv-2608.01301-b31b1b.svg)](https://doi.org/10.48550/arXiv.2608.01301)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21823281-blue.svg)](https://doi.org/10.5281/zenodo.21823281)

---

## Quick start

### 1. Install

```bash
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Multiline commands below use `\` for Linux, macOS, and Git Bash. In PowerShell,
remove the backslashes and enter each command on one line.

### 2. Download a checkpoint

Download the VIFB baseline weights from
[Hugging Face](https://huggingface.co/FengShaner/LPIFM) (recommended for a
single `.pt` file):

```bash
python scripts/download_assets.py --source hf
# saves: checkpoints/lpifm_vifb_baseline_v1.pt
```

Or download the full companion archive from
[Zenodo](https://doi.org/10.5281/zenodo.21823281) and extract
`weights/lpifm_vifb_baseline_v1.pt` into `checkpoints/`:

```bash
python scripts/download_assets.py --source zenodo --include-optional
# saves: release/LPIFM_Zenodo_v1.zip (~3.4 GB)
```

### 3. Add VIFB images

VIFB images are third-party assets and are not included here. Download them
from the [official VIFB repository](https://github.com/xingchenzhang/VIFB),
then use the following layout. Every folder must contain matching scene
filenames.

```text
Dataset/VIFB/
  IR/<scene>.jpg
  VI/<scene>.jpg
  U2Fusion/<scene>.jpg
  SeAFusion/<scene>.jpg
  ...
  VIFB_labels_*.json          # LPIFM preference labels
```

See [`Dataset/VIFB/README.md`](Dataset/VIFB/README.md) for details.

### 4. Compare two fusion results

```bash
python predict.py \
  --config configs/release_inference.yaml \
  --dataset_root Dataset/VIFB \
  --ckpt checkpoints/lpifm_vifb_baseline_v1.pt --weights base \
  --image_name carLight.jpg \
  --a_dir U2Fusion \
  --b_dir SeAFusion
```

---

## Rank fusion methods

### Scenario A — Add one method to the VIFB pool

The paper evaluates 25 VIFB fusion methods. Add your method as a sibling folder
to rank all 26 methods together.

Put your fused images in a new folder next to the other methods (same scene
filenames as `IR/` / `VI/`):

```text
Dataset/VIFB/MyNewFusion/<scene>.jpg
```

Dense pairwise LPIFM + T-BT ranking:

```bash
python -m lpifm.rank_pool \
  --dataset_root Dataset/VIFB \
  --ckpt checkpoints/lpifm_vifb_baseline_v1.pt --weights base \
  --config configs/release_inference.yaml \
  --methods all \
  --extra_method_dirs MyNewFusion \
  --output_dir outputs/rank_my_method
```

Outputs under `--output_dir`:

- `pairwise_decisions.json` — ternary decisions + `d_cal`
- `t_bt_strengths.json` — T-BT strengths π
- `ranked_table.csv` / `ranked_table.md` — ranked method table

For a faster approximate placement, compare only the new method against the
baseline methods:

```bash
python -m lpifm.rank_pool \
  --dataset_root Dataset/VIFB \
  --ckpt checkpoints/lpifm_vifb_baseline_v1.pt --weights base \
  --config configs/release_inference.yaml \
  --methods all \
  --extra_method_dirs MyNewFusion \
  --only_new_vs_all \
  --output_dir outputs/rank_my_method_vs_all
```

---

### Scenario B — Rank a custom method pool

Use the same layout (`IR/`, `VI/`, one folder per fusion method, shared scene
filenames). Point `--dataset_root` at your tree:

```bash
python -m lpifm.rank_pool \
  --dataset_root /path/to/MyFusionPool \
  --ckpt checkpoints/lpifm_vifb_baseline_v1.pt --weights base \
  --config configs/release_inference.yaml \
  --methods all \
  --output_dir outputs/rank_custom_pool
```

Use `--methods MethodA,MethodB,MethodC` to rank only selected folders.

---

## Train or fine-tune LPIFM

### Train on VIFB preference labels

The release training configuration is
[`configs/lpifm_vifb_baseline_v1.yaml`](configs/lpifm_vifb_baseline_v1.yaml).
Its train/validation split is recorded in
[`configs/lpifm_vifb_baseline_v1_split_info.json`](configs/lpifm_vifb_baseline_v1_split_info.json).

```bash
python train.py --config configs/lpifm_vifb_baseline_v1.yaml
```

### Fine-tune on EVAFusion preferences

Use the released VIFB checkpoint for both the primary VIFB model and the EVAFusion starting model. Select the weight field explicitly:

| Paper endpoint | Checkpoint | Inference flag |
| --- | --- | --- |
| VIFB primary | `lpifm_vifb_baseline_v1.pt` (epoch 60) | `--weights base` |
| EVAFusion zero-shot | same VIFB checkpoint | `--weights ema` |
| EVAFusion fine-tuned | `lpifm_evafusion_ft_v1.pt` (end of epoch 3, 25,245 updates) | `--weights base` |

After reconstructing the EVAFusion images, use the test labels from the companion pack. Run these commands from the repository root (adjust the dataset and split paths to your installation):

```bash
python predict.py --config configs/release_inference.yaml \
  --dataset_root Dataset/EVAFusion_LPIFM --labels_json preference_splits/labels_test.json \
  --ckpt checkpoints/lpifm_vifb_baseline_v1.pt --weights ema

python predict.py --config configs/release_inference.yaml \
  --dataset_root Dataset/EVAFusion_LPIFM --labels_json preference_splits/labels_test.json \
  --ckpt checkpoints/lpifm_evafusion_ft_v1.pt --weights base
```

To initialize a fresh transfer run from the same VIFB EMA weights, use a new output directory and the EVAFusion training configuration:

```bash
python train.py --config path/to/evafusion_pref_ft.yaml \
  --out_dir runs/evafusion_pref_ft --init_from checkpoints/lpifm_vifb_baseline_v1.pt --init_weights ema
```

The reported endpoint is the live base model after epoch 3. The archived training schedule used batch size 4, seed 42, a learning rate of 1e-5, a backbone learning-rate factor of 0.5 and one frozen-backbone epoch. Keep the original scheduler horizon when reproducing the first three epochs. Starting in an existing output directory with a latest checkpoint resumes its full state.

---

## Frozen inference settings

The public checkpoint uses the paper's fixed ternary decoder:

```text
d_cal = d / T_cal
d_cal >  0.3  → A better (0)
d_cal < -0.3  → B better (1)
otherwise     → Tie (2)
```

`T_cal = 1.0`. The separate objective-metric protocol uses
`κ* = 0.09`; LPIFM itself does not use `κ*`.

---

## Reproduce the objective-metric protocol (optional)

[`evaluate_protocol.py`](evaluate_protocol.py) compares LPIFM and 19 classical
fusion metrics against the human labels at both the pair and ranking levels.

### Precomputed workbook

Baselines for classical metrics live in
[`Objective_Metrics.xlsx`](Objective_Metrics.xlsx) (one sheet per metric:
**VIFB-13** + VIFF / Nabf / MS-SSIM / SCD / FMI / CC). Pass the workbook as-is:

```bash
python evaluate_protocol.py \
  --gt Dataset/VIFB/VIFB_labels_<setting>_pairwise.json \
  --pred predictions_<setting>.json \
  --metrics-xlsx Objective_Metrics.xlsx \
  --kappa 0.09 \
  --out-dir eval_outputs/<setting> \
  --prefix <setting>
```

### Recompute metrics from images

To rebuild all 13 VIFB metrics before evaluation:

```bash
python evaluate_protocol.py \
  --gt Dataset/VIFB/VIFB_labels_<setting>_pairwise.json \
  --pred predictions_<setting>.json \
  --metrics-xlsx Objective_Metrics.xlsx \
  --images-dir Dataset/VIFB \
  --compute-vifb13 \
  --workers 8 \
  --kappa 0.09 \
  --out-dir eval_outputs/<setting> \
  --prefix <setting>
```

Use `python evaluate_protocol.py --help` to select metric subsets or add the six
extra metrics. The VIFB-13 implementation uses 0–255 RGB input; the extra
metrics use grayscale [0, 1] input.

---

## Useful entry points

```bash
python -m lpifm.rank_pool --help
python predict.py --help
python train.py --help
python evaluate_protocol.py --help
```

Core modules:

- `lpifm/model.py` — LPIFM architecture and loss
- `lpifm/dataset.py` — datasets and transforms
- `lpifm/inference.py` — checkpoint loading and ternary decoding
- `lpifm/ranking.py` — tie-aware Bradley–Terry ranking

---

## Checkpoints

| File | Role |
| --- | --- |
| `checkpoints/lpifm_vifb_baseline_v1.pt` | Main VIFB-trained checkpoint |
| `checkpoints/lpifm_evafusion_ft_v1.pt` | Optional EVAFusion fine-tuned checkpoint (fixed epoch-3 endpoint) |

Checkpoints are downloaded separately and are not committed to GitHub.

**Note on checkpoint size.**
`lpifm_vifb_baseline_v1.pt` is about **2 GB** because it is a full training
checkpoint. Rough contents:

| Contents | Approx. size |
| --- | --- |
| `swa_state_dict` (optional SWA weights) | about 0.4 GB |
| `ema_state_dict` (EVAFusion starting model) | about 0.4 GB |
| `model_state_dict` (base weights) | about 0.4 GB |
| `optimizer_state_dict` | about 0.8 GB |

Prediction and ranking default to base. Legacy `model_variant: auto` also selects base. The CLI flag overrides the YAML setting. A missing requested field raises an error. For compact inference checkpoints, retain the original field name for the desired weights and the model configuration.

## Citation

Please cite the LPIFM paper if you use the code, labels, or checkpoints.
Machine-readable records are in [`CITATION.cff`](CITATION.cff) and
[`CITATION.bib`](CITATION.bib).

```bibtex
@misc{lpifm2026,
  title         = {Ranking Image Fusion the Way Humans Do: A Learned Pairwise Preference Measure for Infrared-Visible Fusion Assessment},
  author        = {Liu, Haoran and Liu, Mingzhe and Li, Peng and Zan, Guibin},
  year          = {2026},
  eprint        = {2608.01301},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2608.01301},
  url           = {https://doi.org/10.48550/arXiv.2608.01301}
}
```

Companion data/weights:
[10.5281/zenodo.21823281](https://doi.org/10.5281/zenodo.21823281).

Please also cite [VIFB](https://github.com/xingchenzhang/VIFB) when using its
images, and cite [EVAFusion](https://github.com/ALKA-Wind/EVAFusion) when using
the fine-tuning pack.

## Licenses

| Asset | License |
| --- | --- |
| Source code | [AGPL-3.0](LICENSE) |
| LPIFM checkpoints and LPIFM-authored labels | [CC BY-NC-SA 4.0](LICENSE_DATA_CC-BY-NC-SA-4.0.txt) |
| VIFB and EVAFusion source images | Their respective third-party terms |

Third-party image assets (VIFB, EVAFusion) are not redistributed here; see
[`LICENSE_DATA_CC-BY-NC-SA-4.0.txt`](LICENSE_DATA_CC-BY-NC-SA-4.0.txt).
