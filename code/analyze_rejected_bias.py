"""P0-1 sensitivity analysis: does the Subset C organ-derivation gate bias L2?

Compares the 50 retained COVID-19 CT images of Subset C with the 160 candidates
that the gate rejected, using the same L2 protocol (all parseable masks, one-to-one
matching against the single reference lesion).

Outputs a table and `preds/rejected_l2/bias_analysis.json`.
"""
import json, os
import numpy as np
from PIL import Image

TAUS = (0.1, 0.3, 0.5)


def load(p):
    m = np.array(Image.open(p))
    return m[:, :, 0] if m.ndim == 3 else m


def iou(a, b):
    a, b = a > 0, b > 0
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / float(u) if u else 0.0


def collect(entries, pred_dir, gt_dir, gt_key):
    rows = []
    for e in entries:
        d = os.path.join(pred_dir, e['id'])
        masks = []
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.startswith('mask_') and f.endswith('.png'):
                    masks.append(load(os.path.join(d, f)))
        gt = load(os.path.join(gt_dir, e[gt_key])) if gt_key else None
        rows.append({'id': e['id'], 'n': len(masks),
                     'ious': [iou(m, gt) for m in masks] if gt is not None else [],
                     'lesion_px': int((gt > 0).sum()) if gt is not None else e.get('lesion_area_px', 0)})
    return rows


def metrics(rows, t):
    tp = fp = fn = 0
    for r in rows:
        best = max(r['ious']) if r['ious'] else 0.0
        if best >= t:
            tp += 1
            fp += r['n'] - 1
        else:
            fp += r['n']
            fn += 1
    p = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * rec / (p + rec) if (p + rec) else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=p, recall=rec, f1=f1)


def main():
    flow = json.load(open('medhiergcg_bench/subset_c_expanded/candidate_flow.json'))
    acc_files = [x['file'] for x in flow['covid']['examined_stats'] if x['accepted']]

    # retained: the 50 COVID images inside Subset C
    exp = json.load(open('medhiergcg_bench/subset_c_expanded/annotations.json'))
    retained_entries = []
    for e in exp['entries']:
        if e['source_dataset'] == 'COVID-19_CT':
            retained_entries.append({'id': e['id'], 'lesion_mask_file': e['lesion_mask_file']})
    retained = collect(retained_entries, 'medhiergcg_bench/preds/expanded_allmasks',
                       'medhiergcg_bench/subset_c_expanded/lesion_masks', 'lesion_mask_file')

    rej = json.load(open('medhiergcg_bench/subset_c_rejected/annotations.json'))
    rejected = collect(rej['entries'], 'medhiergcg_bench/preds/rejected_l2',
                       'medhiergcg_bench/subset_c_rejected/masks', 'mask_file')

    out = {'retained_n': len(retained), 'rejected_n': len(rejected)}
    print(f"{'group':10s} {'n':>4s} {'mask-gen':>9s} {'lesion px (median)':>19s}")
    for name, rows in [('retained', retained), ('rejected', rejected)]:
        gen = np.mean([1 if r['n'] > 0 else 0 for r in rows]) * 100
        px = np.median([r['lesion_px'] for r in rows])
        print(f"{name:10s} {len(rows):4d} {gen:8.1f}% {px:19.0f}")
        out[name] = {'n': len(rows), 'mask_gen_rate': round(gen, 1),
                     'lesion_px_median': float(px),
                     'lesion_px_q1': float(np.percentile([r['lesion_px'] for r in rows], 25)),
                     'lesion_px_q3': float(np.percentile([r['lesion_px'] for r in rows], 75))}

    print()
    for t in TAUS:
        mr, mj = metrics(retained, t), metrics(rejected, t)
        print(f"IoU>={t}:  retained  R={mr['recall']:.3f} P={mr['precision']:.3f} F1={mr['f1']:.3f} "
              f"(TP/FP/FN {mr['tp']}/{mr['fp']}/{mr['fn']})")
        print(f"          rejected  R={mj['recall']:.3f} P={mj['precision']:.3f} F1={mj['f1']:.3f} "
              f"(TP/FP/FN {mj['tp']}/{mj['fp']}/{mj['fn']})")
        out[f'tau_{t}'] = {'retained': mr, 'rejected': mj}

    json.dump(out, open('medhiergcg_bench/preds/rejected_l2/bias_analysis.json', 'w'), indent=2)
    print('\nsaved -> preds/rejected_l2/bias_analysis.json')


if __name__ == '__main__':
    main()
