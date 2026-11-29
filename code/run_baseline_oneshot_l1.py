"""
One-shot L1 baseline for Subset A (reviewer 5.4).

Compares UniBiomed single-call (one-shot) multi-organ segmentation against
HierGCG's per-organ decomposition, to test whether the per-organ querying
itself hurts segmentation quality (the paper claims per-organ Dice 0.738 is
"comparable to single-call", but previously provided no single-call number).

One-shot prompt: a single call listing every organ present in the image
(same organ-name information as per-organ, but in one call). Produced masks
are associated to ground-truth organs by best-IoU match (an optimistic upper
bound, consistent with the Flat GCG baseline convention). If a GT organ has
no matching produced mask, it is recorded as a miss (Dice=0).

Reports macro Dice / IoU / HD95 over all 331 organ instances, and over the
323 instances used by the per-organ eval (8 aorta complete-misses excluded),
plus query count (per-organ = 331 queries vs one-shot = 100 queries).

Usage:
  python medhiergcg_bench/run_baseline_oneshot_l1.py --limit 3   # smoke test
  python medhiergcg_bench/run_baseline_oneshot_l1.py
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
from evaluate import dice_score, iou_score, hausdorff_distance_95


def load_model():
    from transformers import AutoModel, AutoTokenizer
    model = AutoModel.from_pretrained(
        'Luffy503/UniBiomed', trust_remote_code=True,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        use_flash_attn=True).eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained('Luffy503/UniBiomed', trust_remote_code=True)
    return model, tokenizer


def load_mask(path):
    a = np.array(Image.open(path).convert('L'))
    return (a > 0).astype(np.uint8)


def oneshot_masks(model, tokenizer, image, organ_names):
    """One flat call listing all organs in the image; return produced masks."""
    prompt = '<image>Please segment ' + ', '.join(organ_names) + '.'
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
    parser.add_argument('--gt-dir', default=os.path.join(BENCH, 'subset_a_organ_seg'))
    parser.add_argument('--output', default=os.path.join(BENCH, 'preds', 'baseline_oneshot_l1'))
    args = parser.parse_args()

    ann = json.load(open(os.path.join(args.gt_dir, 'annotations.json')))
    entries = ann['entries'][:args.limit] if args.limit else ann['entries']
    os.makedirs(args.output, exist_ok=True)
    print(f'Subset A one-shot baseline: {len(entries)} images')

    model, tokenizer = load_model()

    all_organs = []   # list of dicts: name, dice, iou, hd95, found
    for i, entry in enumerate(entries):
        img_id = entry['id']
        img = Image.open(os.path.join(args.gt_dir, 'images', entry['image_file'])).convert('RGB')
        organ_names = [o['name'] for o in entry['organs']]

        masks = oneshot_masks(model, tokenizer, img, organ_names)

        for organ in entry['organs']:
            gt = load_mask(os.path.join(args.gt_dir, 'masks', organ['mask_file']))
            best = None
            best_iou = 0.0
            for m in masks:
                v = iou_score(m, gt)
                if v > best_iou:
                    best_iou = v
                    best = m
            if best is None:
                all_organs.append({'name': organ['name'], 'dice': 0.0,
                                   'iou': 0.0, 'hd95': float('inf'),
                                   'found': False, 'id': img_id})
            else:
                all_organs.append({
                    'name': organ['name'],
                    'dice': round(dice_score(best, gt), 4),
                    'iou': round(best_iou, 4),
                    'hd95': round(hausdorff_distance_95(best, gt), 2),
                    'found': True, 'id': img_id,
                })
        torch.cuda.empty_cache()
        if (i + 1) % 10 == 0:
            print(f'  [{i+1}/{len(entries)}]')

    def macro(orgs):
        if not orgs:
            return 0.0, 0.0, float('inf')
        d = np.mean([o['dice'] for o in orgs])
        iou = np.mean([o['iou'] for o in orgs])
        hd = np.mean([o['hd95'] for o in orgs if o['hd95'] != float('inf')])
        return round(float(d), 4), round(float(iou), 4), round(float(hd), 2) if hd == hd else float('inf')

    d_all, i_all, h_all = macro(all_organs)
    # exclude the 8 aorta complete-misses for direct comparison to per-organ 0.738
    organs_323 = [o for o in all_organs if not (o['name'] == 'aorta' and not o['found'])]
    d_323, i_323, h_323 = macro(organs_323)

    n = len(all_organs)
    found = sum(1 for o in all_organs if o['found'])
    summary = {
        'experiment': 'UniBiomed one-shot (single-call) multi-organ segmentation',
        'n_organs_all': n,
        'n_organs_323': len(organs_323),
        'dice_all': d_all,
        'iou_all': i_all,
        'hd95_all': h_all,
        'dice_323': d_323,
        'iou_323': i_323,
        'hd95_323': h_323,
        'found_rate': round(found / n, 4) if n else 0,
        'queries': len(entries),  # one call per image
    }
    out = {'results': all_organs, 'summary': summary}
    out_path = os.path.join(args.output, 'eval_results.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f'\n{summary["experiment"]}:')
    for k, v in summary.items():
        print(f'  {k}: {v}')
    print(f'Saved to {out_path}')


if __name__ == '__main__':
    main()
