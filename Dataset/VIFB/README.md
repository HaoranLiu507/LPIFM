# VIFB data layout

This directory combines third-party VIFB images with LPIFM-authored preference
labels. The images are not distributed in this GitHub repository.

## 1. Download the images

Obtain the benchmark from the
[official VIFB repository](https://github.com/xingchenzhang/VIFB), then place
the source and fused images here:

```text
Dataset/VIFB/
  IR/
  VI/
  ADF/  CBF/  CNN/  ...  U2Fusion/  SeAFusion/  ...
  MyNewFusion/          # optional: results from your method
```

Each folder must use the same scene filenames. For example,
`IR/carLight.jpg`, `VI/carLight.jpg`, and
`U2Fusion/carLight.jpg` must refer to the same scene.

## 2. Preference-label files

Files named `VIFB_labels_*.json` contain LPIFM's pairwise labels:

- `0` — candidate A is better
- `1` — candidate B is better
- `2` — Tie

These labels are released under
[CC BY-NC-SA 4.0](../../LICENSE_DATA_CC-BY-NC-SA-4.0.txt). The complete label
pack and split manifests are also included in the companion Zenodo release
([10.5281/zenodo.21823281](https://doi.org/10.5281/zenodo.21823281)).

Return to the [main README](../../README.md) for prediction, ranking, and
training commands.
