# LPIFM

**Learned Perceptual Image Fusion Measure** compares two fused images of the same infrared–visible scene and predicts which fusion is better (A, B, or Tie). You can also rank your own set of fusion methods or insert a new method into the fixed VIFB benchmark. [Paper](https://doi.org/10.48550/arXiv.2608.01301)

## Compare two fused images

Install the dependencies from the repository root. If you have the compact `lpifm_vifb_paper_e60_base.pt` (421 MB) or the original `lpifm_vifb_baseline_v1.pt`, place it in `checkpoints/`. The examples use the compact file first and fall back to v1. To download the published v1 checkpoint (2.11 GB), run `python scripts/download_assets.py --legacy-v1 --source hf`.

```sh
python -m pip install -r requirements.txt
```

Place four matching files under `data/my_pool/`, for example `IR/scene.png`, `VI/scene.png`, `MethodA/scene.png`, and `MethodB/scene.png`, then run:

```sh
python predict.py --config configs/release_inference.yaml --dataset_root data/my_pool --image_name scene.png --a_dir MethodA --b_dir MethodB
```

## Rank your own methods

Keep `IR/`, `VI/`, and one folder per fusion method (at least two) under `data/my_pool/`, using matching scene filenames across folders. This command compares every method pair on all shared scenes and writes `pairwise_decisions.json`, `ranked_table.csv`, and `ranked_table.md` to `outputs/my_pool/`.

```sh
python -m lpifm.rank_pool --dataset_root data/my_pool --methods all --output_dir outputs/my_pool
```

## Add a method to the VIFB benchmark

Prepare the 21 canonical VIFB scenes and 25 reference methods under `data/VIFB_reference/` (the 6,300 reference human judgments are already included in `Dataset/VIFB/`), then place your 21 fused images in `data/VIFB_reference/MyMethod/` (matched by scene stem; `.png` and other standard formats are accepted).

Place the all-data checkpoint `lpifm_vifb_full_e60_base.pt` in `checkpoints/`. [VIFB setup](Dataset/VIFB/README.md) · [Weight availability](configs/release_assets.json)

```sh
python -m lpifm.rank_pool --model full --dataset_root data/VIFB_reference --insert_vifb MyMethod --output_dir outputs/insertion
```

LPIFM predicts 525 new comparisons between your method and the 25 reference methods, combines them with the 6,300 existing human judgments among the reference methods, and outputs rankings for all 26 methods.

<details>
<summary>Training and EVAFusion transfer</summary>

Train on VIFB with `train.py` using either the baseline (16 scenes, 19 methods) or all-data (21 scenes, 25 methods) configuration. New runs train and save `base` weights by default. Set `training.ema.enabled` or `training.swa.enabled` to `true` independently to save a weight average. [Baseline configuration](configs/lpifm_vifb_baseline_v1.yaml) · [All-data configuration](configs/lpifm_vifb_full_e60.yaml)

```sh
python train.py --config configs/lpifm_vifb_baseline_v1.yaml --dataset_root data/VIFB_reference
```

For EVAFusion transfer, the planned Zenodo v2 release provides `LPIFM_data_and_configs.zip` and `lpifm_vifb_paper_e60_ema.pt`. Extract the ZIP contents into `companion/` at the repository root, reconstruct the image tree at `Dataset/EVAFusion_LPIFM/` following `companion/evafusion_finetune_dataset/README.md`, and place `lpifm_vifb_paper_e60_ema.pt` in `checkpoints/`. [Transfer configuration](configs/lpifm_evafusion_transfer.yaml)

```sh
python train.py --config configs/lpifm_evafusion_transfer.yaml --out_dir runs/evafusion --init_from checkpoints/lpifm_vifb_paper_e60_ema.pt --init_weights ema --stop_after_epoch 3
```

For EVAFusion inference, use `--ckpt checkpoints/lpifm_evafusion_ft_e3_base.pt --weights base` for the fine-tuned model or `--ckpt checkpoints/lpifm_vifb_paper_e60_ema.pt --weights ema` for zero-shot inference. For batch inference with `predict.py`, pass a supplied preference split with `--labels_json`. To rank candidates within one scene, pass that scene’s `id_*` folders to `lpifm.rank_pool` as a comma-separated list with `--methods`.

</details>

Code uses AGPL-3.0. LPIFM weights and author-created labels use CC BY-NC-SA 4.0. Source images retain their upstream terms. [Hugging Face](https://huggingface.co/FengShaner/LPIFM) · [Zenodo v1](https://doi.org/10.5281/zenodo.21823281) · [Citation](CITATION.cff)
