"""
Flat GCG + geometric post-processing baseline for Subset C (L3).

This is the reviewer's most-emphasized missing baseline ("Flat GCG + geometric
post-processing is the most direct alternative, must compare").

Idea: instead of HierGCG's HIERARCHICAL decomposition (a separate targeted
per-organ query "segment <organ>" PLUS a separate "describe abnormality"
query), use UniBiomed's native single-call GCG with ONE flat prompt that asks
for both the organ and the abnormality together. The resulting flat masks are
then fed into the SAME deterministic L3 operator (compute_relations) as
HierGCG. This isolates whether the hierarchical decomposition itself adds
value over a single flat call, holding the L3 relation computation fixed.

Mask association: the flat output's masks are associated to "organ" vs
"lesion" by best-IoU match to the ground-truth organ/lesion mask (standard
detection-evaluation convention). This is an OPTIMISTIC upper bound for the
flat baseline -- if it still underperforms HierGCG, the conclusion that the
decomposition helps is robust.

Runs in the UniBiomed conda env (torch 2.3.1+cu121).

Usage:
  python medhiergcg_bench/run_baseline_flatgcg.py --gt-dir medhiergcg_bench/subset_c_hierarchical --output medhiergcg_bench/preds/baseline_flatgcg
  python medhiergcg_bench/run_baseline_flatgcg.py --limit 3   # smoke test
"""
import os, sys, json, argparse, re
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


def flat_gcg_masks(model, tokenizer, image, organ_name):
    """Single flat call: a generic multi-region request (no per-organ /
    per-lesion decomposition). Returns the list of produced masks.

    Note: UniBiomed's native GCG is single-grounded-phrase per call; the
    organ-specific compound prompt (``segment {organ} and describe the
    abnormality``) collapses into report mode and emits no mask. The generic
    ``segment all organs and lesions`` prompt is the closest faithful
    non-decomposed alternative that actually yields masks, so we use it."""
    prompt = '<image>Please segment all organs and lesions in this image.'
    pred = model.predict_forward(image=image, text=prompt, tokenizer=tokenizer)
    masks = []
    for m in pred.get('prediction_masks', []):
        if isinstance(m, np.ndarray) and m.ndim >= 2:
            mask = m[0] if m.ndim == 3 else m
            if int(mask.sum()) > 50:
                masks.append(mask)
    return masks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--gt-dir', default=os.path.join(BENCH, 'subset_c_hierarchical'))
    parser.add_argument('--output', default=os.path.join(BENCH, 'preds', 'baseline_flatgcg'))
    args = parser.parse_args()

    ann = json.load(open(os.path.join(args.gt_dir, 'annotations.json')))
    entries = ann['entries'][:args.limit] if args.limit else ann['entries']
    os.makedirs(args.output, exist_ok=True)
    print(f'Subset C ({args.gt_dir}): {len(entries)} images (Flat GCG + L3)')

    model, tokenizer = load_model()
    results = []
    cont_correct = pos_correct = 0

    for i, entry in enumerate(entries):
        img_id = entry['id']
        img = Image.open(os.path.join(args.gt_dir, 'images', entry['image_file'])).convert('RGB')
        organ_gt = load_mask(os.path.join(args.gt_dir, 'organ_masks', entry['organ_mask_file']))
        lesion_gt = load_mask(os.path.join(args.gt_dir, 'lesion_masks', entry['lesion_mask_file']))
        organ_name = entry['organ_name']

        masks = flat_gcg_masks(model, tokenizer, img, organ_name)

        # Associate each flat mask to organ vs lesion by best-IoU to GT.
        organ_mask = lesion_mask = None
        organ_iou = lesion_iou = 0.0
        for m in masks:
            oi = iou(m, organ_gt)
            li = iou(m, lesion_gt)
            if oi >= li and oi > organ_iou:
                organ_iou = oi; organ_mask = m
            if li >= oi and li > lesion_iou:
                lesion_iou = li; lesion_mask = m

        out_subdir = os.path.join(args.output, img_id)
        os.makedirs(out_subdir, exist_ok=True)
        if organ_mask is not None:
            save_mask(organ_mask, os.path.join(out_subdir, 'organ.png'))
        if lesion_mask is not None:
            save_mask(lesion_mask, os.path.join(out_subdir, 'lesion.png'))

        gt_rel = entry['relations']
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
        if cont_match:
            cont_correct += 1
        if pos_match:
            pos_correct += 1

        results.append({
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
        })
        torch.cuda.empty_cache()
        if (i + 1) % 5 == 0:
            print(f'  [{i+1}/{len(entries)}]')

    n = len(results)
    summary = {
        'experiment': 'Flat GCG (single call) + L3 operator',
        'containment_accuracy': round(cont_correct / n, 4) if n else 0,
        'direction_accuracy': round(pos_correct / n, 4) if n else 0,
        'organ_found_rate': round(sum(1 for r in results if r['organ_found']) / n, 4) if n else 0,
        'lesion_found_rate': round(sum(1 for r in results if r['lesion_found']) / n, 4) if n else 0,
        'n': n,
    }
    out = {'results': results, 'summary': summary}
    out_path = os.path.join(args.output, 'eval_results.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f'\n{summary["experiment"]}:')
    for k, v in summary.items():
        print(f'  {k}: {v}')
    print(f'Saved to {out_path}')


if __name__ == '__main__':
    main()
