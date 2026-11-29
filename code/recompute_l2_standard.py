"""Recompute L2 (Subset B) metrics under standard one-to-one TP/FP/FN matching.

Motivation (CMIG Round 23 review, P0-1): the original evaluate.py counted false
positives only on images WITHOUT a ground-truth target; since every Subset B
image has one GT target, that definition yields precision = 1.000 by
construction. This script recomputes with the standard detection convention:

    TP = matched prediction with IoU >= t
    FN = unmatched ground-truth targets
    FP = unmatched predicted masks
    Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2PR/(P+R)

Operational prediction set: the single saved segmentation mask per image
(<id>/lesion.png); 73 of 100 images yield a saved mask. A saved mask whose IoU
is below the threshold is simultaneously one FP and (its image's GT) one FN.

Inputs: preds/subset_b/eval_results.json (per-image best IoU vs the single
reference target), preds/subset_b/predictions.json (n_masks, whether any mask
was produced). Outputs TP/FP/FN/P/R/F1 at IoU > 0.1/0.3/0.5.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
EV = os.path.join(HERE, 'preds', 'subset_b', 'eval_results.json')
PR = os.path.join(HERE, 'preds', 'subset_b', 'predictions.json')

ev = json.load(open(EV))
preds = {p['id']: p['n_masks'] for p in json.load(open(PR))}
results = ev['results']

n_gt = sum(1 for r in results if r['has_gt'])
n_pred_masks = sum(1 for r in results if preds[r['id']] > 0)
print(f'images={len(results)}  GT targets={n_gt}  saved predicted masks={n_pred_masks}')

rows = []
for t in (0.1, 0.3, 0.5):
    tp = sum(1 for r in results if r['has_gt'] and r['iou'] >= t)
    fn = n_gt - tp
    fp = sum(1 for r in results if preds[r['id']] > 0 and r['iou'] < t)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * rec / (p + rec) if (p + rec) else 0.0
    rows.append((t, tp, fp, fn, p, rec, f1))
    print(f'IoU>={t}: TP={tp} FP={fp} FN={fn}  Precision={p:.3f}  Recall={rec:.3f}  F1={f1:.3f}')

mean_iou_det = sum(r['iou'] for r in results if r['iou'] >= 0.1) / max(
    1, sum(1 for r in results if r['iou'] >= 0.1))
print(f'mean IoU of matched detections (IoU>=0.1): {mean_iou_det:.3f}')

out = {
    'definition': 'standard one-to-one matching: TP=IoU>=t; FN=unmatched GT; FP=unmatched predicted mask',
    'n_images': len(results),
    'n_gt_targets': n_gt,
    'n_saved_predicted_masks': n_pred_masks,
    'per_threshold': [
        {'threshold': t, 'tp': tp, 'fp': fp, 'fn': fn,
         'precision': round(p, 4), 'recall': round(rec, 4), 'f1': round(f1, 4)}
        for t, tp, fp, fn, p, rec, f1 in rows
    ],
}
with open(os.path.join(HERE, 'preds', 'subset_b', 'eval_results_standard.json'), 'w') as f:
    json.dump(out, f, indent=1)
print('saved -> preds/subset_b/eval_results_standard.json')
