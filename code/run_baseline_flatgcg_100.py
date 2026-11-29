"""
Flat GCG + L3 baseline re-run on the 100-image Subset C main set.

Reviewer request (round 4, expert 1 item 5.1): the Flat GCG + L3 baseline was
previously reported only on the 26-image pilot; re-run it on the SAME 100-image
main set used by HierGCG so the comparison is on an identical test set.

This script runs the flat prompt ONCE per image and computes TWO association
schemes from the SAME produced masks:

  B1 (oracle-assisted, matches the existing baseline convention):
      organ/lesion masks are associated by best-IoU match to ground truth.
      This is an optimistic upper bound (identical to run_baseline_flatgcg.py).

  B2 (deployment-realistic, reviewer item 5.2):
      NO ground truth is used for association. Masks are assigned by the
      anatomical prior "organ > lesion in area" (verified to hold for all 100
      images: organ/lesion area ratio median 14.4x, min 4.4x). The largest
      produced mask is the organ, the smallest is the lesion. If fewer than 2
      distinct masks are produced, the flat model failed to separate the two
      structures and containment is recorded as a miss.

This isolates the effect of GT-matching (oracle) vs. GT-free association.

Usage:
  python medhiergcg_bench/run_baseline_flatgcg_100.py --limit 3   # smoke
  python medhiergcg_bench/run_baseline_flatgcg_100.py
"""
import os, sys, json, argparse
import numpy as np
from PIL import Image

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
BENCH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BENCH, '..'))
sys.path.insert(0, BENCH)

import torch
from eval_oracle import compute_relations, load_mask
from run_inference import save_mask


def load_model():
    from transformers import AutoModel, AutoTokenizer
    model = AutoModel.from_pretrained(
        'Luffy503/UniBiomed', trust_remote_code=True,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        use_flash_attn=True).eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained('Luffy503/UniBiomed', trust_remote_code=True)
    return model, tokenizer


def iou(a, b):
    a = (a > 0); b = (b > 0)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union > 0 else 0.0


def flat_gcg_masks(model, tokenizer, image):
    """Flat single-call masks + raw text (identical prompt to existing baseline)."""
    prompt = '<image>Please segment all organs and lesions in this image.'
    pred = model.predict_forward(image=image, text=prompt, tokenizer=tokenizer)
    raw = pred.get('prediction', '')
    masks = []
    for m in pred.get('prediction_masks', []):
        if isinstance(m, np.ndarray) and m.ndim >= 2:
            mask = m[0] if m.ndim == 3 else m
            if int(mask.sum()) > 50:
                masks.append(mask)
    return masks, raw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--gt-dir', default=os.path.join(BENCH, 'subset_c_expanded'))
    parser.add_argument('--output', default=os.path.join(BENCH, 'preds', 'baseline_flatgcg_100'))
    args = parser.parse_args()

    ann = json.load(open(os.path.join(args.gt_dir, 'annotations.json')))
    entries = ann['entries'][:args.limit] if args.limit else ann['entries']
    os.makedirs(args.output, exist_ok=True)
    print(f'Subset C main set ({args.gt_dir}): {len(entries)} images (Flat GCG + L3)')

    model, tokenizer = load_model()

    b1_results = []   # oracle-assisted
    b2_results = []   # deployment-realistic (area prior)

    for i, entry in enumerate(entries):
        img_id = entry['id']
        img = Image.open(os.path.join(args.gt_dir, 'images', entry['image_file'])).convert('RGB')
        organ_gt = load_mask(os.path.join(args.gt_dir, 'organ_masks', entry['organ_mask_file']))
        lesion_gt = load_mask(os.path.join(args.gt_dir, 'lesion_masks', entry['lesion_mask_file']))
        organ_name = entry['organ_name']

        masks, raw = flat_gcg_masks(model, tokenizer, img)

        out_subdir = os.path.join(args.output, img_id)
        os.makedirs(out_subdir, exist_ok=True)
        for k, m in enumerate(masks):
            save_mask(m, os.path.join(out_subdir, f'mask_{k}.png'))
        with open(os.path.join(out_subdir, 'raw.txt'), 'w', encoding='utf-8') as f:
            f.write(raw)

        gt_rel = entry['relations']

        # ---- B1: oracle-assisted (best-IoU to GT) ----
        organ_mask = lesion_mask = None
        organ_iou = lesion_iou = 0.0
        for m in masks:
            oi = iou(m, organ_gt); li = iou(m, lesion_gt)
            if oi >= li and oi > organ_iou:
                organ_iou = oi; organ_mask = m
            if li >= oi and li > lesion_iou:
                lesion_iou = li; lesion_mask = m
        if organ_mask is not None:
            save_mask(organ_mask, os.path.join(out_subdir, 'organ_oracle.png'))
        if lesion_mask is not None:
            save_mask(lesion_mask, os.path.join(out_subdir, 'lesion_oracle.png'))

        b1_results.append(_eval_entry(
            img_id, entry, organ_mask, lesion_mask, organ_name, gt_rel,
            organ_iou, lesion_iou))

        # ---- B2: deployment-realistic (area prior, no GT) ----
        areas = [(int(m.sum()), m) for m in masks]
        if len(areas) >= 2:
            areas.sort(key=lambda t: t[0])
            o2 = areas[-1][1]   # largest -> organ
            l2 = areas[0][1]    # smallest -> lesion
            save_mask(o2, os.path.join(out_subdir, 'organ_area.png'))
            save_mask(l2, os.path.join(out_subdir, 'lesion_area.png'))
        else:
            o2 = l2 = None      # flat model failed to separate two structures
        b2_results.append(_eval_entry(
            img_id, entry, o2, l2, organ_name, gt_rel, 0.0, 0.0))

        torch.cuda.empty_cache()
        if (i + 1) % 10 == 0:
            print(f'  [{i+1}/{len(entries)}]')

    b1_summary = _summarize('Flat GCG (oracle-assisted best-IoU) + L3', b1_results)
    b2_summary = _summarize('Flat GCG (deployment-realistic area-prior) + L3', b2_results)

    out = {
        'oracle_assisted': {'results': b1_results, 'summary': b1_summary},
        'deployment_realistic': {'results': b2_results, 'summary': b2_summary},
    }
    out_path = os.path.join(args.output, 'eval_results.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print('\n===== B1: oracle-assisted =====')
    for k, v in b1_summary.items():
        print(f'  {k}: {v}')
    print('===== B2: deployment-realistic =====')
    for k, v in b2_summary.items():
        print(f'  {k}: {v}')
    print(f'Saved to {out_path}')


def _eval_entry(img_id, entry, organ_mask, lesion_mask, organ_name, gt_rel,
                organ_iou, lesion_iou):
    if organ_mask is not None and lesion_mask is not None:
        pred_rel = compute_relations(organ_mask, lesion_mask, organ_name)
    else:
        pred_rel = {'contained': None, 'relative_position': None}

    cont_match = pred_rel.get('contained') == gt_rel.get('contained')
    gt_pos = gt_rel.get('relative_position', '')
    pred_pos = pred_rel.get('relative_position', '')
    if gt_pos and pred_pos:
        pos_match = len(set(gt_pos.split(' and ')) & set(pred_pos.split(' and '))) > 0
    else:
        pos_match = False

    return {
        'id': img_id,
        'source': entry['source_dataset'],
        'organ_found': organ_mask is not None,
        'lesion_found': lesion_mask is not None,
        'organ_iou': round(organ_iou, 4),
        'lesion_iou': round(lesion_iou, 4),
        'gt_contained': gt_rel.get('contained'),
        'pred_contained': pred_rel.get('contained'),
        'containment_correct': cont_match,
        'gt_position': gt_pos,
        'pred_position': pred_pos,
        'position_correct': pos_match,
    }


def _summarize(experiment, results):
    n = len(results)
    both = [r for r in results if r['organ_found'] and r['lesion_found']]
    cont_correct = sum(1 for r in results if r['containment_correct'])
    cond_cont_correct = sum(1 for r in both if r['containment_correct'])
    pos_correct = sum(1 for r in results if r['position_correct'])
    return {
        'experiment': experiment,
        'n': n,
        'organ_found_rate': round(sum(1 for r in results if r['organ_found']) / n, 4) if n else 0,
        'lesion_found_rate': round(sum(1 for r in results if r['lesion_found']) / n, 4) if n else 0,
        'containment_accuracy': round(cont_correct / n, 4) if n else 0,
        'conditional_containment_accuracy': round(cond_cont_correct / len(both), 4) if both else 0,
        'n_both_found': len(both),
        'direction_accuracy': round(pos_correct / n, 4) if n else 0,
    }


if __name__ == '__main__':
    main()
