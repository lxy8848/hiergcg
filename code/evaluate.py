"""
HierGCG Evaluation Metrics

Implements three-level evaluation:
  L1: Organ segmentation (Dice, IoU, HD95)
  L2: Lesion localization (Detection Rate, IoU, FP/Img, F1)
  L3: Spatial relations (Containment Acc, Position Acc)

Usage:
  python evaluate.py --pred <pred_dir> --gt <gt_dir> --subset <a|b|c>
"""
import os, sys, json, argparse
import numpy as np
from PIL import Image
from scipy import ndimage


# ═══════════════════════════════════════════════════════════════════
# L1: Organ Segmentation Metrics
# ═══════════════════════════════════════════════════════════════════

def dice_score(pred, gt):
    """Dice coefficient between two binary masks."""
    p = (pred > 0).astype(np.float64)
    g = (gt > 0).astype(np.float64)
    intersection = (p * g).sum()
    denominator = p.sum() + g.sum()
    if denominator == 0:
        return 1.0  # both empty
    return 2.0 * intersection / denominator


def iou_score(pred, gt):
    """IoU (Jaccard) between two binary masks."""
    p = (pred > 0).astype(bool)
    g = (gt > 0).astype(bool)
    union = np.logical_or(p, g).sum()
    intersection = np.logical_and(p, g).sum()
    if union == 0:
        return 1.0
    return intersection / union


def hausdorff_distance_95(pred, gt):
    """95th percentile Hausdorff distance."""
    p = (pred > 0).astype(bool)
    g = (gt > 0).astype(bool)
    if not p.any() or not g.any():
        return float('inf')

    # Distance transform from each boundary
    p_dist = ndimage.distance_transform_edt(~p)
    g_dist = ndimage.distance_transform_edt(~g)

    # Boundary points
    p_boundary = p & ~ndimage.binary_erosion(p)
    g_boundary = g & ~ndimage.binary_erosion(g)

    # Distances from pred boundary to GT surface
    d_pg = g_dist[p_boundary]
    # Distances from GT boundary to pred surface
    d_gp = p_dist[g_boundary]

    all_distances = np.concatenate([d_pg, d_gp])
    return float(np.percentile(all_distances, 95))


def evaluate_organ_segmentation(pred_dir, gt_dir, annotations):
    """Evaluate L1: organ segmentation on Subset A."""
    results = []
    for entry in annotations['entries']:
        img_id = entry['id']
        organ_results = []
        for organ in entry['organs']:
            gt_mask_path = os.path.join(gt_dir, 'masks', organ['mask_file'])
            pred_mask_path = os.path.join(pred_dir, img_id, f"{organ['name'].replace(' ', '_')}.png")

            if not os.path.exists(pred_mask_path):
                organ_results.append({
                    'organ': organ['name'],
                    'dice': 0.0, 'iou': 0.0, 'hd95': float('inf'),
                    'found': False,
                })
                continue

            gt_mask = np.array(Image.open(gt_mask_path))
            pred_mask = np.array(Image.open(pred_mask_path))
            if gt_mask.ndim == 3: gt_mask = gt_mask[:, :, 0]
            if pred_mask.ndim == 3: pred_mask = pred_mask[:, :, 0]

            organ_results.append({
                'organ': organ['name'],
                'dice': round(dice_score(pred_mask, gt_mask), 4),
                'iou': round(iou_score(pred_mask, gt_mask), 4),
                'hd95': round(hausdorff_distance_95(pred_mask, gt_mask), 2),
                'found': True,
            })

        results.append({
            'id': img_id,
            'source': entry['source_dataset'],
            'modality': entry['modality'],
            'organs': organ_results,
        })
    return results


# ═══════════════════════════════════════════════════════════════════
# L2: Lesion Localization Metrics
# ═══════════════════════════════════════════════════════════════════

def evaluate_lesion_localization(pred_dir, gt_dir, annotations, iou_threshold=0.1):
    """Evaluate L2: lesion localization on Subset B."""
    results = []
    n_tp, n_fn, n_fp = 0, 0, 0
    iou_list = []

    for entry in annotations['entries']:
        img_id = entry['id']
        gt_mask_path = os.path.join(gt_dir, 'masks', entry['mask_file'])
        pred_mask_path = os.path.join(pred_dir, img_id, 'lesion.png')

        gt_mask = np.array(Image.open(gt_mask_path))
        if gt_mask.ndim == 3: gt_mask = gt_mask[:, :, 0]
        gt_mask = (gt_mask > 0)

        has_gt = gt_mask.sum() > 100

        if not os.path.exists(pred_mask_path):
            detected = False
            pred_iou = 0.0
        else:
            pred_mask = np.array(Image.open(pred_mask_path))
            if pred_mask.ndim == 3: pred_mask = pred_mask[:, :, 0]
            pred_mask = (pred_mask > 0)
            pred_iou = iou_score(pred_mask, gt_mask) if has_gt else 0.0
            detected = pred_iou >= iou_threshold and pred_mask.sum() > 100

        if has_gt:
            if detected:
                n_tp += 1
                iou_list.append(pred_iou)
            else:
                n_fn += 1
        else:
            if pred_mask_path and os.path.exists(pred_mask_path):
                pred_mask = np.array(Image.open(pred_mask_path))
                if pred_mask.ndim == 3: pred_mask = pred_mask[:, :, 0]
                if (pred_mask > 0).sum() > 100:
                    n_fp += 1

        results.append({
            'id': img_id,
            'lesion_type': entry['lesion_type'],
            'modality': entry['modality'],
            'has_gt': bool(has_gt),
            'detected': bool(detected),
            'iou': round(float(pred_iou), 4),
        })

    n_total = n_tp + n_fn
    detection_rate = n_tp / n_total if n_total > 0 else 0
    avg_iou = np.mean(iou_list) if iou_list else 0
    n_images = len(results)
    fp_per_img = n_fp / n_images if n_images > 0 else 0

    precision = n_tp / (n_tp + n_fp) if (n_tp + n_fp) > 0 else 0
    recall = detection_rate
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    summary = {
        'detection_rate': round(recall, 4),
        'avg_iou_detected': round(avg_iou, 4),
        'fp_per_image': round(fp_per_img, 4),
        'precision': round(precision, 4),
        'f1': round(f1, 4),
        'tp': n_tp, 'fn': n_fn, 'fp': n_fp,
    }
    return results, summary


# ═══════════════════════════════════════════════════════════════════
# L3: Spatial Relation Metrics
# ═══════════════════════════════════════════════════════════════════

def centroid(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return (xs.mean(), ys.mean())


def compute_pred_relations(pred_organ, pred_lesion, organ_name='organ'):
    """Compute spatial relations from predicted masks."""
    intersection = np.logical_and(pred_lesion > 0, pred_organ > 0).sum()
    lesion_area = (pred_lesion > 0).sum()
    containment = intersection / lesion_area if lesion_area > 0 else 0

    organ_c = centroid(pred_organ)
    lesion_c = centroid(pred_lesion)

    relations = {
        'contained': bool(containment > 0.3),
        'containment_ratio': round(float(containment), 3),
    }

    if organ_c and lesion_c:
        dx = lesion_c[0] - organ_c[0]
        dy = lesion_c[1] - organ_c[1]
        h, w = pred_organ.shape[1], pred_organ.shape[0]
        dx_norm, dy_norm = dx / w, dy / h

        parts = []
        if dy_norm < -0.05: parts.append('above')
        elif dy_norm > 0.05: parts.append('below')
        if dx_norm < -0.05: parts.append('left')
        elif dx_norm > 0.05: parts.append('right')
        relations['relative_position'] = ' and '.join(parts) if parts else 'centered'

    return relations


def evaluate_spatial_relations(pred_dir, gt_dir, annotations):
    """Evaluate L3: spatial relations on Subset C."""
    results = []
    cont_correct, pos_correct, n_valid = 0, 0, 0

    for entry in annotations['entries']:
        img_id = entry['id']
        gt_relations = entry['relations']

        # Load GT masks
        organ_gt = np.array(Image.open(os.path.join(gt_dir, 'organ_masks', entry['organ_mask_file'])))
        lesion_gt = np.array(Image.open(os.path.join(gt_dir, 'lesion_masks', entry['lesion_mask_file'])))
        if organ_gt.ndim == 3: organ_gt = organ_gt[:, :, 0]
        if lesion_gt.ndim == 3: lesion_gt = lesion_gt[:, :, 0]

        # Load predicted masks (if exist)
        organ_pred_path = os.path.join(pred_dir, img_id, 'organ.png')
        lesion_pred_path = os.path.join(pred_dir, img_id, 'lesion.png')

        if os.path.exists(organ_pred_path) and os.path.exists(lesion_pred_path):
            organ_pred = np.array(Image.open(organ_pred_path))
            lesion_pred = np.array(Image.open(lesion_pred_path))
            if organ_pred.ndim == 3: organ_pred = organ_pred[:, :, 0]
            if lesion_pred.ndim == 3: lesion_pred = lesion_pred[:, :, 0]
            pred_relations = compute_pred_relations(organ_pred, lesion_pred)
        else:
            pred_relations = {'contained': None, 'relative_position': None}

        # Compare
        cont_match = pred_relations.get('contained') == gt_relations.get('contained')
        gt_pos = gt_relations.get('relative_position', '')
        pred_pos = pred_relations.get('relative_position', '')

        # Partial match for position (any shared keyword)
        if gt_pos and pred_pos:
            gt_keywords = set(gt_pos.split(' and '))
            pred_keywords = set(pred_pos.split(' and '))
            pos_match = len(gt_keywords & pred_keywords) > 0
        else:
            pos_match = False

        if cont_match: cont_correct += 1
        if pos_match: pos_correct += 1
        n_valid += 1

        results.append({
            'id': img_id,
            'gt_containment': gt_relations.get('contained'),
            'pred_containment': pred_relations.get('contained'),
            'containment_correct': cont_match,
            'gt_position': gt_pos,
            'pred_position': pred_pos,
            'position_correct': pos_match,
        })

    summary = {
        'containment_accuracy': round(cont_correct / n_valid, 4) if n_valid else 0,
        'position_accuracy': round(pos_correct / n_valid, 4) if n_valid else 0,
        'n_valid': n_valid,
    }
    return results, summary


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='HierGCG Evaluation')
    parser.add_argument('--pred', required=True, help='Prediction directory')
    parser.add_argument('--gt', required=True, help='GT directory (subset folder)')
    parser.add_argument('--subset', choices=['a', 'b', 'c'], required=True)
    parser.add_argument('--output', default=None, help='Output JSON path')
    args = parser.parse_args()

    gt_ann_path = os.path.join(args.gt, 'annotations.json')
    annotations = json.load(open(gt_ann_path))

    output = {'subset': args.subset}

    if args.subset == 'a':
        print('Evaluating L1: Organ Segmentation...')
        results = evaluate_organ_segmentation(args.pred, args.gt, annotations)

        # Aggregate
        all_dice, all_iou, all_hd95 = [], [], []
        by_organ = {}
        for r in results:
            for o in r['organs']:
                if o['found']:
                    all_dice.append(o['dice'])
                    all_iou.append(o['iou'])
                    all_hd95.append(o['hd95'])
                    by_organ.setdefault(o['organ'], []).append(o['dice'])

        output['results'] = results
        output['summary'] = {
            'mean_dice': round(np.mean(all_dice), 4) if all_dice else 0,
            'mean_iou': round(np.mean(all_iou), 4) if all_iou else 0,
            'mean_hd95': round(np.mean(all_hd95), 2) if all_hd95 else 0,
            'n_organs_evaluated': len(all_dice),
            'by_organ_dice': {k: round(np.mean(v), 4) for k, v in sorted(by_organ.items())},
        }

    elif args.subset == 'b':
        print('Evaluating L2: Lesion Localization...')
        results, summary = evaluate_lesion_localization(args.pred, args.gt, annotations)
        output['results'] = results
        output['summary'] = summary

    elif args.subset == 'c':
        print('Evaluating L3: Spatial Relations...')
        results, summary = evaluate_spatial_relations(args.pred, args.gt, annotations)
        output['results'] = results
        output['summary'] = summary

    # Save
    out_path = args.output or os.path.join(args.pred, f'eval_subset_{args.subset}.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f'\n{"=" * 50}')
    print(f'Subset {args.subset.upper()} Evaluation Summary:')
    for k, v in output['summary'].items():
        if k == 'by_organ_dice':
            print(f'  {k}:')
            for ok, ov in v.items():
                print(f'    {ok}: {ov}')
        else:
            print(f'  {k}: {v}')
    print(f'\nResults saved to: {out_path}')


if __name__ == '__main__':
    main()
