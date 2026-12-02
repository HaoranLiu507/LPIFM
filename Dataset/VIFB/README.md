# VIFB reference images and labels

The canonical LPIFM reference pool contains 21 infrared–visible scenes and one fused image for each of 25 reference methods per scene. The preference label files are included in this directory; source and reference images are obtained separately. [VIFB upstream](https://github.com/xingchenzhang/VIFB)

The NSCT-HRCNN archive provides the source images and all 25 reference methods used by LPIFM. [Reference image archive](https://doi.org/10.5281/zenodo.14921833)

## Prepare and verify the reference pool

Download `NSCT-HRCNN on VIFB.zip` from Zenodo record 14921833. From the LPIFM repository root, pass a destination path that does not yet exist (for example `data/VIFB_reference`). The script verifies the archive, selects the 25 reference methods, and writes the decoded RGB pixels as lossless PNG data while keeping the original `.jpg` filenames referenced in the label JSONs. Keep `Dataset/VIFB/` in the repository for the labels.

```sh
python scripts/prepare_vifb_reference.py prepare --archive "NSCT-HRCNN on VIFB.zip" --output data/VIFB_reference
```

The release manifest matches the exact decoded RGB pixels used to train LPIFM for all 567 images (42 source images and 525 fused references). `prepare` verifies these pixels automatically; if you already have an existing local copy, check it with:

```sh
python scripts/prepare_vifb_reference.py verify --root data/VIFB_reference
```

Pass the prepared directory as `--dataset_root` for prediction, VIFB benchmark insertion, or VIFB training.

## Local layout

```text
data/VIFB_reference/
  IR/carLight.jpg
  VI/carLight.jpg
  ADF/carLight.jpg
  U2Fusion/carLight.jpg
  ...
  MyMethod/carLight.png
  ...
```

Preserve the exact case of method and scene names. General `predict.py` and custom-pool `lpifm.rank_pool` runs require identical filenames including extensions across folders. Fixed VIFB insertion (`--insert_vifb`) matches candidate images by scene stem, so your method folder can use `.png` (or `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`, `.webp`) without converting to `.jpg`. Place exactly one image per canonical scene in your new method folder, and choose a folder name that does not collide with `IR`, `VI`, or any of the 25 reference methods.

**Reference methods (25).** `ADF`, `CBF`, `CNN`, `DLF`, `FPDE`, `GFCE`, `GFF`, `GTF`, `HMSD_GF`, `Hybrid_MSD`, `IFCNN`, `IFEVIP`, `LP_SR`, `LatLRR`, `MGFF`, `MSVD`, `NSCT_SR`, `RP_SR`, `ResNet`, `SeAFusion`, `SwinFusion`, `TIF`, `U2Fusion`, `VSMWLS`, `YDTR`.

**Scenes (21).** `carLight`, `carShadow`, `carWhite`, `elecbike`, `fight`, `kettle`, `labMan`, `man`, `manCall`, `manCar`, `manWalking`, `manlight`, `manwithbag`, `nightCar`, `peopleshadow`, `running`, `snow`, `tricycle`, `walking`, `walking2`, `walkingnight`.

## Label files

| File | Purpose |
| --- | --- |
| `VIFB_labels_all_images_all_methods_pairwise.json` | All 6,300 adjudicated human comparisons (one unordered pair of distinct methods per scene). Used as the fixed reference pool for T-BT insertion. |
| `VIFB_labels_full_labels.json` | Full-data training only: both orientations of the 6,300 human comparisons plus 525 same-method Tie entries (13,125 records total). |
| `VIFB_labels_exclude_U2Fusion-Hybrid_MSD-MGFF-FPDE-GTF-NSCT_SR_allowself.json` | Paper training pool before the scene split (7,581 records); the paper baseline trains on 16 scenes and 19 methods. |
| `VIFB_labels_seen_images_seen_methods_pairwise.json` | Seen scenes, seen methods (S-I/S-M), 2,736 comparisons. |
| `VIFB_labels_unseen_images_unseen_methods_pairwise.json` | Unseen scenes, unseen methods (U-I/U-M), 75 comparisons. |
| `VIFB_labels_unseen_images_all_methods_pairwise.json` | Unseen scenes, all methods (U-I/All-M), 1,500 comparisons. |
| `VIFB_labels_all_images_unseen_methods_pairwise.json` | All scenes, unseen methods (All-I/U-M), 315 comparisons. |

Each record has `a_path`, `b_path`, and `label`: `0` favors A, `1` favors B, and `2` denotes Tie for two methods on the same scene. Swapping A and B flips `0` and `1` while keeping `2` unchanged. [Code and examples](../../README.md) · [Label license](../../LICENSE_DATA_CC-BY-NC-SA-4.0.txt)
