"""Extract 51-D EAMSC-BS features for every image below a folder of class sub-folders.

Example (NEU-DET as stored in this repository):
    python scripts/extract_features.py datasets/NEU-DET results/features/neu_eamsc_bs.npz

The output .npz holds X (n x 51), filenames, labels (class-folder names), feature_names and
image paths. Images are processed at their native size (NEU: 200 x 200). For other datasets,
the manuscript's X-SDD protocol first converts images to 200 x 200 grayscale (--resize 200).
"""
import argparse
import pathlib
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from eamsc_bs import FEATURE_NAMES, eamsc_bs, gray_read  # noqa: E402

EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def find_images(root):
    items = []
    for p in sorted(pathlib.Path(root).rglob('*')):
        if p.suffix.lower() in EXTS:
            items.append((p, p.parent.name))
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('image_root')
    ap.add_argument('output')
    ap.add_argument('--resize', type=int, default=None, help='resize to N x N with INTER_AREA first')
    ap.add_argument('--limit', type=int, default=None, help='only the first N images (smoke test)')
    args = ap.parse_args()

    items = find_images(args.image_root)[:args.limit]
    if not items:
        sys.exit(f'No images found under {args.image_root}')
    X, times = [], []
    for i, (p, _) in enumerate(items, 1):
        g = gray_read(p)
        if args.resize:
            g = cv2.resize(g, (args.resize, args.resize), interpolation=cv2.INTER_AREA)
        t0 = time.perf_counter()
        X.append(eamsc_bs(g))
        times.append(time.perf_counter() - t0)
        if i % 100 == 0:
            print(f'{i}/{len(items)}', flush=True)
    X = np.vstack(X)
    assert np.isfinite(X).all()
    out = pathlib.Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, filenames=np.array([p.name for p, _ in items]),
                        labels=np.array([c for _, c in items]), paths=np.array([str(p) for p, _ in items]),
                        feature_names=np.array(FEATURE_NAMES))
    t = np.array(times) * 1000
    print(f'{len(items)} images -> {out}  shape {X.shape}')
    print(f'extraction time per image: mean {t.mean():.0f} ms, median {np.median(t):.0f} ms '
          f'(this machine; not comparable to the manuscript benchmark)')


if __name__ == '__main__':
    main()
