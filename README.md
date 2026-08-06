# LPIFM

**Learned Perceptual Image Fusion Measure**

Official implementation of *Ranking Image Fusion the Way Humans Do: A Learned
Pairwise Preference Measure for Infrared–Visible Fusion Assessment*.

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
| GitHub | Source code and examples | This repository |
| Zenodo | Checkpoints, labels, configs, and objective metrics | Added after DOI minting |
| Hugging Face | Model checkpoint mirror | Added after repository publication |

The Zenodo DOI and Hugging Face repository ID are intentionally left unset
until those records are public. After they exist, update
[`scripts/download_assets.py`](scripts/download_assets.py) and the citation
files.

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

After the Zenodo or Hugging Face release is public, run:

```bash
python scripts/download_assets.py
```

The baseline checkpoint will be saved as
`checkpoints/lpifm_vifb_baseline_v1.pt`. Before publication, the script exits
with a clear message because the release URLs are still placeholders.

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
  --ckpt checkpoints/lpifm_vifb_baseline_v1.pt \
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
  --ckpt checkpoints/lpifm_vifb_baseline_v1.pt \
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
  --ckpt checkpoints/lpifm_vifb_baseline_v1.pt \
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
  --ckpt checkpoints/lpifm_vifb_baseline_v1.pt \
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

- Init from the VIFB baseline checkpoint.
- Learning rate **1e-5**, **3-epoch** FT (`evafusion_pref_ft` recipe).
- The paper reports the **best checkpoint at epoch 3**, released as
  `lpifm_evafusion_ft_v1.pt`.
- The Zenodo pack provides preference labels and reconstruction metadata. It
  does not redistribute upstream EVAFusion images.

Recommended setup:

1. Copy / download the EVAFusion preference pack; set `dataset.root` and
   `dataset.labels_json` in a FT YAML (start from `configs/lpifm_vifb_baseline_v1.yaml`).
2. Set `training.learning_rate: 1.0e-5`, `training.epochs: 3`.
3. Initialize from the VIFB baseline weights (place
   `checkpoints/lpifm_vifb_baseline_v1.pt` as the run's starting
   `latest_checkpoint.pt` under your `--out_dir`, or load via your usual
   checkpoint restore path in `train.py`).
4. For paper numbers, use the **best checkpoint at epoch 3**
   (`lpifm_evafusion_ft_v1.pt`).

```bash
python train.py \
  --config path/to/evafusion_pref_ft.yaml \
  --out_dir runs/evafusion_pref_ft
```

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
| `checkpoints/lpifm_evafusion_ft_v1.pt` | Optional EVAFusion fine-tuned checkpoint (best at epoch 3) |

Checkpoints are downloaded separately and are not committed to GitHub.

## Citation

Please cite the LPIFM paper if you use the code, labels, or checkpoints.
Machine-readable records are provided in [`CITATION.cff`](CITATION.cff) and
[`CITATION.bib`](CITATION.bib); publication fields will be completed when the
paper and Zenodo record are public.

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
