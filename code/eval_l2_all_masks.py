"""Recompute Subset B metrics over the COMPLETE prediction set (PESM P0-2).

Background
----------
`run_inference.py` persisted only `masks[0]` per image, so the earlier metrics
implicitly assumed that the first produced mask is the only prediction.  That
conflates output ordering with detection quality.  Here every parseable mask
returned by the L2 query is kept, and standard one-to-one matching is applied:

    TP = matched prediction with IoU >= t      (at most one per image: one GT)
    FN = reference target with no prediction at IoU >= t
    FP = every predicted mask that is not the TP

Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = harmonic mean.

Also reported: the legacy "first mask only" numbers, so the effect of the
protocol change is explicit.

Usage:
    python eval_l2_all_masks.py \
        --bench medhiergcg_bench/subset_b_lesion \
        --preds medhiergcg_bench/preds/subset_b_allmasks
"""
import os, json, argparse
import numpy as np
from PIL import Image

THRESHOLDS = (0.1, 0.3, 0.5)


def load_mask(path):
    m = np.array(Image.open(path))
    return m[:, :, 0] if m.ndim == 3 else m


def iou(a, b):
    a = a > 0
    b = b > 0
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union) if union else 0.0


def collect(bench_dir, preds_dir, ann):
    rows = []
    for e in ann['entries']:
        gt_path = os.path.join(bench_dir, 'masks', e['mask_file'])
        gt = load_mask(gt_path)
        d = os.path.join(preds_dir, e['id'])
        masks = []
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.startswith('mask_') and f.endswith('.png'):
                    masks.append(load_mask(os.path.join(d, f)))
        # precompute IoU once; the bootstrap then only re-aggregates numbers
        ious = [iou(m, gt) for m in masks]
        rows.append({'id': e['id'], 'n_masks': len(masks), 'ious': ious})
    return rows


def metrics(rows, t, use='all'):
    tp = fp = fn = 0
    tps = []
    for r in rows:
        ious = r['ious'] if use == 'all' else r['ious'][:1]
        n = len(ious)
        best = max(ious) if ious else 0.0
        if best >= t:
            tp += 1
            fp += n - 1
            tps.append(best)
        else:
            fp += n
            fn += 1
    p = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * rec / (p + rec) if (p + rec) else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=p, recall=rec, f1=f1,
                n_tp_masks=len(tps), mean_iou_tp=float(np.mean(tps)) if tps else 0.0)


def bootstrap(rows, t, n=10000, seed=42, use='all'):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(rows))
    out = {'precision': [], 'recall': [], 'f1': []}
    for _ in range(n):
        sample = [rows[i] for i in rng.choice(idx, size=len(rows), replace=True)]
        m = metrics(sample, t, use)
        for k in out:
            out[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default='medhiergcg_bench/subset_b_lesion')
    ap.add_argument('--preds', default='medhiergcg_bench/preds/subset_b_allmasks')
    ap.add_argument('--out', default='medhiergcg_bench/preds/subset_b/eval_all_masks.json')
    ap.add_argument('--boot', type=int, default=10000)
    args = ap.parse_args()

    ann = json.load(open(os.path.join(args.bench, 'annotations.json')))
    rows = collect(args.bench, args.preds, ann)

    n_masks = sum(r['n_masks'] for r in rows)
    n_with = sum(1 for r in rows if r['n_masks'])
    print(f'images={len(rows)}  total predicted masks={n_masks}  images with >=1 mask={n_with}\n')

    out = {'n_images': len(rows), 'n_masks_total': n_masks, 'n_images_with_mask': n_with,
           'per_threshold': []}

    for t in THRESHOLDS:
        allm = metrics(rows, t, 'all')
        first = metrics(rows, t, 'first')
        ci = bootstrap(rows, t, args.boot, use='all')
        print(f'IoU>={t}')
        print(f'  ALL masks   TP={allm["tp"]:3d} FP={allm["fp"]:3d} FN={allm["fn"]:3d} '
              f'P={allm["precision"]:.3f} R={allm["recall"]:.3f} F1={allm["f1"]:.3f} '
              f'meanTPIoU={allm["mean_iou_tp"]:.3f}')
        print(f'  FIRST only  TP={first["tp"]:3d} FP={first["fp"]:3d} FN={first["fn"]:3d} '
              f'P={first["precision"]:.3f} R={first["recall"]:.3f} F1={first["f1"]:.3f}')
        print(f'  95% CI (all): P {ci["precision"][0]:.3f}-{ci["precision"][1]:.3f}  '
              f'R {ci["recall"][0]:.3f}-{ci["recall"][1]:.3f}  '
              f'F1 {ci["f1"][0]:.3f}-{ci["f1"][1]:.3f}\n')
        out['per_threshold'].append({'threshold': t, 'all_masks': allm, 'first_mask_only': first,
                                     'bootstrap_ci_all_masks': ci})

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print('saved ->', args.out)


if __name__ == '__main__':
    main()
