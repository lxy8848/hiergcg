"""L3 sensitivity analysis: first-produced mask vs best-IoU mask (PESM P0-2/P0-3).

The original pipeline rule keeps the first mask produced by the L2 query and
uses it for relation evaluation.  Here the same deterministic L3 operator is
applied twice:

  Rule A (original)  lesion mask := mask_0  (first produced)
  Rule B (sensitivity) lesion mask := argmax IoU(mask_k, reference lesion)

Both rules keep the *predicted* organ mask; the reference organ/lesion masks are
used only to define the reference labels and, for Rule B, to select among the
predicted lesion masks.  Rule B is therefore oracle-assisted at the mask-selection
step and is reported only as an upper-bound sensitivity check, never as the
primary protocol.

Outputs: containment agreement (conditional on both masks), end-to-end success,
containment-ratio MAE, per-rule.

Usage:
    python eval_l3_all_masks.py \
        --bench medhiergcg_bench/subset_c_expanded \
        --preds medhiergcg_bench/preds/expanded_allmasks
"""
import os, json, argparse
import numpy as np
from PIL import Image

TAU = 0.3


def load_mask(p):
    m = np.array(Image.open(p))
    return m[:, :, 0] if m.ndim == 3 else m


def iou(a, b):
    a, b = a > 0, b > 0
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / float(u) if u else 0.0


def containment(lesion, organ):
    l = (lesion > 0)
    n = l.sum()
    if n == 0:
        return 0.0
    return float(np.logical_and(l, organ > 0).sum()) / float(n)


def run(rows, rule):
    n_both = n_correct = n_e2e = 0
    errs = []
    for r in rows:
        if r['organ'] is None or not r['masks']:
            continue
        organ = r['organ']
        if rule == 'first':
            lesion = r['masks'][0]
        else:
            lesion = max(r['masks'], key=lambda m: iou(m, r['gt_lesion']))
        n_both += 1
        ratio = containment(lesion, organ)
        pred_contained = ratio > TAU
        ok = (pred_contained == bool(r['ref_contained']))
        n_correct += int(ok)
        n_e2e += int(ok and r['organ'] is not None)
        errs.append(abs(ratio - r['ref_ratio']))
    cont = n_correct / n_both if n_both else 0.0
    e2e = n_e2e / len(rows) if rows else 0.0
    return dict(n_evaluated=n_both, n_containment_correct=n_correct,
                conditional_containment=cont, n_e2e_correct=n_e2e,
                end_to_end=e2e, ratio_mae=float(np.mean(errs)) if errs else 0.0,
                ratio_medae=float(np.median(errs)) if errs else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default='medhiergcg_bench/subset_c_expanded')
    ap.add_argument('--preds', default='medhiergcg_bench/preds/expanded_allmasks')
    ap.add_argument('--out', default='medhiergcg_bench/preds/expanded_hiergcg/eval_l3_all_masks.json')
    args = ap.parse_args()

    ann = json.load(open(os.path.join(args.bench, 'annotations.json')))
    rows = []
    for e in ann['entries']:
        d = os.path.join(args.preds, e['id'])
        organ = None
        if os.path.exists(os.path.join(d, 'organ.png')):
            organ = load_mask(os.path.join(d, 'organ.png'))
        masks = []
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.startswith('mask_') and f.endswith('.png'):
                    masks.append(load_mask(os.path.join(d, f)))
        rows.append({
            'id': e['id'],
            'organ': organ,
            'masks': masks,
            'gt_lesion': load_mask(os.path.join(args.bench, 'lesion_masks', e['lesion_mask_file'])),
            'ref_contained': e['relations']['contained'],
            'ref_ratio': e['relations']['containment_ratio'],
        })

    print(f"images={len(rows)}  organ detected={sum(1 for r in rows if r['organ'] is not None)}  "
          f"lesion masks generated={sum(1 for r in rows if r['masks'])}  "
          f"total masks={sum(len(r['masks']) for r in rows)}\n")

    out = {'n_images': len(rows), 'tau': TAU}
    for rule in ('first', 'best_iou'):
        m = run(rows, rule)
        out[rule] = m
        print(f"[{rule:9s}] evaluated={m['n_evaluated']:3d}  ContAcc={m['conditional_containment']*100:5.1f}%  "
              f"E2E={m['end_to_end']*100:5.1f}%  ratioMAE={m['ratio_mae']:.3f}  MedAE={m['ratio_medae']:.3f}")
        if rule == 'best_iou':
            out['best_iou']['note'] = 'oracle-assisted mask selection; upper-bound sensitivity only'
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, 'w'), indent=2)
    print('\nsaved ->', args.out)


if __name__ == '__main__':
    main()
