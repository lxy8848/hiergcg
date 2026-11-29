"""
P0-2 (CMIG roadmap): organ-relative directional baseline.

The current L3 directional operator uses centroid-to-centroid displacement,
which is highly sensitive to organ localization error (0% directional accuracy
on the 100-image set). This script evaluates an alternative, equally
training-free operator — organ-relative bbox-normalized coordinates — on the
SAME masks, to test whether the failure is attributable to the centroid
reference (vs. something more fundamental).

For each not-contained pair we compute the directional label with:
  (A) centroid displacement (the original operator), and
  (B) organ-relative bbox-normalized coordinates (lesion centroid relative to
      the organ's bounding box, thirds-based left/center/right + above/middle/below).

Both are run on (i) GT organ+lesion masks (Oracle — the operator-semantics
ceiling) and (ii) HierGCG predicted organ+lesion masks (end-to-end). Directional
accuracy is reported as strict (exact label match) and loose (keyword overlap),
matching the paper's convention.

This is entirely offline — it only reads the already-saved predicted masks and
ground truth, no MLLM inference.

Usage:
  python medhiergcg_bench/compute_directional_baseline.py
"""
import os, json, argparse
import numpy as np
from PIL import Image

BENCH = os.path.dirname(os.path.abspath(__file__))


def load_mask(path):
    m = np.array(Image.open(path))
    if m.ndim == 3:
        m = m[:, :, 0]
    return m


def centroid(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return (float(xs.mean()), float(ys.mean()))


def bbox(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max()))


def centroid_direction(organ_mask, lesion_mask):
    """Original operator: centroid-to-centroid displacement (matches build script)."""
    organ_c = centroid(organ_mask)
    lesion_c = centroid(lesion_mask)
    if not organ_c or not lesion_c:
        return None
    dx = lesion_c[0] - organ_c[0]
    dy = lesion_c[1] - organ_c[1]
    H, W = organ_mask.shape
    dx_norm = dx / W
    dy_norm = dy / H
    parts = []
    if dy_norm < -0.05:
        parts.append('above')
    elif dy_norm > 0.05:
        parts.append('below')
    if dx_norm < -0.05:
        parts.append('left')
    elif dx_norm > 0.05:
        parts.append('right')
    return ' and '.join(parts) if parts else 'centered'


def organ_relative_direction(organ_mask, lesion_mask):
    """Organ-relative bbox-normalized coordinates (thirds-based)."""
    bb = bbox(organ_mask)
    lesion_c = centroid(lesion_mask)
    if not bb or not lesion_c:
        return None
    xmin, xmax, ymin, ymax = bb
    if xmax <= xmin or ymax <= ymin:
        return None
    xn = (lesion_c[0] - xmin) / (xmax - xmin)
    yn = (lesion_c[1] - ymin) / (ymax - ymin)
    parts = []
    if yn < 1.0 / 3.0:
        parts.append('above')
    elif yn > 2.0 / 3.0:
        parts.append('below')
    if xn < 1.0 / 3.0:
        parts.append('left')
    elif xn > 2.0 / 3.0:
        parts.append('right')
    return ' and '.join(parts) if parts else 'centered'


def match(gt_pos, pred_pos, strict):
    if not gt_pos or not pred_pos:
        return False
    if strict:
        return gt_pos == pred_pos
    return len(set(gt_pos.split(' and ')) & set(pred_pos.split(' and '))) > 0


def eval_pairs(pairs, strict):
    """pairs: list of (gt_pos, pred_pos). Returns accuracy."""
    if not pairs:
        return 0.0, 0
    correct = sum(1 for g, p in pairs if match(g, p, strict))
    return correct / len(pairs), correct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt-dir', default=os.path.join(BENCH, 'subset_c_expanded'))
    ap.add_argument('--pred-dir', default=os.path.join(BENCH, 'preds', 'expanded_hiergcg'))
    args = ap.parse_args()

    ann = json.load(open(os.path.join(args.gt_dir, 'annotations.json')))

    # Collect pairs
    oracle_centroid = []   # (gt_pos, centroid_dir(GT))
    oracle_rel = []        # (gt_pos, organ_rel_dir(GT))
    pred_centroid = []     # (gt_pos, centroid_dir(pred))
    pred_rel = []          # (gt_pos, organ_rel_dir(pred))

    n_nc = 0
    for e in ann['entries']:
        rel = e['relations']
        if rel.get('contained'):
            continue  # only not-contained pairs carry a directional label
        n_nc += 1
        gt_pos = rel.get('relative_position', '')

        gt_org = load_mask(os.path.join(args.gt_dir, 'organ_masks', e['organ_mask_file']))
        gt_les = load_mask(os.path.join(args.gt_dir, 'lesion_masks', e['lesion_mask_file']))

        oracle_centroid.append((gt_pos, centroid_direction(gt_org, gt_les)))
        oracle_rel.append((gt_pos, organ_relative_direction(gt_org, gt_les)))

        p_org = os.path.join(args.pred_dir, e['id'], 'organ.png')
        p_les = os.path.join(args.pred_dir, e['id'], 'lesion.png')
        if os.path.exists(p_org) and os.path.exists(p_les):
            po = load_mask(p_org)
            pl = load_mask(p_les)
            pred_centroid.append((gt_pos, centroid_direction(po, pl)))
            pred_rel.append((gt_pos, organ_relative_direction(po, pl)))

    print(f'not-contained pairs (GT): {n_nc}')
    print(f'not-contained pairs with both pred masks: {len(pred_centroid)}')
    print()

    report = {}
    for name, pairs in [
        ('oracle_centroid', oracle_centroid),
        ('oracle_organ_relative', oracle_rel),
        ('pred_centroid', pred_centroid),
        ('pred_organ_relative', pred_rel),
    ]:
        s_acc, s_n = eval_pairs(pairs, strict=True)
        l_acc, l_n = eval_pairs(pairs, strict=False)
        report[name] = {
            'n': len(pairs),
            'strict_accuracy': round(s_acc, 4),
            'strict_correct': s_n,
            'loose_accuracy': round(l_acc, 4),
            'loose_correct': l_n,
        }
        print(f'{name:24s} n={len(pairs):3d}  strict={s_acc:.3f} ({s_n})  loose={l_acc:.3f} ({l_n})')

    out = os.path.join(BENCH, 'preds', 'directional_baseline_results.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f'\nSaved to {out}')


if __name__ == '__main__':
    main()
