# Datasets

## NEU-DET (included)

The NEU surface-defect database, NEU-DET distribution (Song and Yan, *Applied Surface Science* 285 (2013) 858–864; https://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/index.htm). It remains under its originators' terms.

```text
NEU-DET/
  train/images/<class>/*.jpg        240 per class, 1,440 in total
  train/annotations/*.xml           Pascal VOC boxes (not used: the study uses image-level labels only)
  validation/images/<class>/*.jpg   60 per class, 360 in total
  validation/annotations/*.xml
```

Classes: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`. Labels are taken from the class folder names.

Checked in this repository (2026-12-17):

| | Expected | Present |
|---|---:|---:|
| Training images | 1,440 | 1,440 |
| Validation images | 360 | 360 |
| Training annotations | 1,440 | 1,439 |
| Validation annotations | 360 | 361 |

`crazing_240.xml` belongs to the training image `train/images/crazing/crazing_240.jpg` but is filed under `validation/annotations/`. It has been left as uploaded. The annotations are not used by any experiment.

**Duplicate:** `train/images/patches/patches_105.jpg` is byte-identical to `patches_101.jpg` (MD5 `24f39e0f91f95e4c785052ac4d3e49a6`). It is kept here as part of the original data but **excluded from every experiment**, so the study uses 1,799 images. No other byte-identical pair exists.

How these images map onto the study's 1,151 / 288 / 360 partitions is defined only by the frozen manifest (`splits/README.md`). The internal-test images come from the official *training* directory.

## X-SDD (not included)

Feng X, Gao X, Luo L. X-SDD: a new benchmark for hot rolled steel strip surface defects detection. *Symmetry* 2021;13(4):706. doi:10.3390/sym13040706. Also on IEEE DataPort, doi:10.21227/k1wr-rc37.

Notebook 15 (Part B) expects one sub-folder per class (`SECOND_DATASET_DIR`). The manuscript's protocol: remove byte-identical duplicates (9 removed, 1,351 images), convert to 200 × 200 grayscale, then a stratified 60/20/20 split with seed 42.
