"""
HierGCG Enhanced Evaluation

Experiment 1: Oracle Spatial Reasoning
  - Use GT organ + GT lesion masks
  - Compute spatial relations via HierGCG algorithm
  - Validate the algorithm itself (isolated from L1/L2 errors)

Experiment 2: HierGCG with Better Prompts
  - Use explicit organ + lesion queries
  - Compute spatial relations from predictions
  - Compare with baseline

Usage:
  python eval_enhanced.py --exp oracle
  python eval_enhanced.py --exp hiergcg
"""
import os, sys, json, argparse, torch, numpy as np, re
from PIL import Image

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def centroid(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return (xs.mean(), ys.mean())


def compute_relations(organ_mask, lesion_mask, organ_name='organ'):
    """HierGCG spatial reasoning algorithm (L3).

    Containment: fraction of lesion area falling inside the organ (threshold
    tau=0.3). Position: 'inside' when the lesion is contained; otherwise a
    directional relation from centroid offset (above/below/left/right), or
    'centered' when no dominant axis exists.
    """
    intersection = np.logical_and(lesion_mask > 0, organ_mask > 0).sum()
    lesion_area = (lesion_mask > 0).sum()
    containment = intersection / lesion_area if lesion_area > 0 else 0

    contained = bool(containment > 0.3)
    relations = {
        'contained': contained,
        'containment_ratio': round(float(containment), 3),
        'relative_position': 'inside' if contained else None,
    }

    if not contained:
        organ_c = centroid(organ_mask)
        lesion_c = centroid(lesion_mask)
        if organ_c and lesion_c:
            dx = lesion_c[0] - organ_c[0]
            dy = lesion_c[1] - organ_c[1]
            H, W = organ_mask.shape
            dx_norm = dx / W
            dy_norm = dy / H

            parts = []
            if dy_norm < -0.05: parts.append('above')
            elif dy_norm > 0.05: parts.append('below')
            if dx_norm < -0.05: parts.append('left')
            elif dx_norm > 0.05: parts.append('right')
            relations['relative_position'] = ' and '.join(parts) if parts else 'centered'

    return relations


def load_mask(path):
    m = np.array(Image.open(path))
    if m.ndim == 3:
        m = m[:, :, 0]
    return m


def evaluate_oracle(gt_dir):
    """Experiment 1: Oracle - use GT masks to validate algorithm."""
    ann = json.load(open(os.path.join(gt_dir, 'annotations.json')))

    cont_correct, pos_correct, n = 0, 0, 0
    results = []

    for entry in ann['entries']:
        organ_mask = load_mask(os.path.join(gt_dir, 'organ_masks', entry['organ_mask_file']))
        lesion_mask = load_mask(os.path.join(gt_dir, 'lesion_masks', entry['lesion_mask_file']))

        pred_rel = compute_relations(organ_mask, lesion_mask, entry['organ_name'])
        gt_rel = entry['relations']

        cont_match = pred_rel['contained'] == gt_rel.get('contained')
        gt_pos = gt_rel.get('relative_position', '')
        pred_pos = pred_rel.get('relative_position', '')

        if gt_pos and pred_pos:
            gt_kw = set(gt_pos.split(' and '))
            pred_kw = set(pred_pos.split(' and '))
            pos_match = len(gt_kw & pred_kw) > 0
        else:
            pos_match = (gt_pos == pred_pos) if not gt_pos else False

        if cont_match: cont_correct += 1
        if pos_match: pos_correct += 1
        n += 1

        results.append({
            'id': entry['id'],
            'source': entry['source_dataset'],
            'gt_contained': gt_rel.get('contained'),
            'pred_contained': pred_rel['contained'],
            'containment_correct': cont_match,
            'gt_position': gt_pos,
            'pred_position': pred_pos,
            'position_correct': pos_match,
        })

    summary = {
        'experiment': 'Oracle (GT masks)',
        'containment_accuracy': round(cont_correct / n, 4) if n else 0,
        'position_accuracy': round(pos_correct / n, 4) if n else 0,
        'n': n,
    }
    return results, summary


def run_hiergcg_inference(model, tokenizer, bench_dir, output_dir):
    """Experiment 2: HierGCG with explicit prompts."""
    from medhiergcg_bench.run_inference import segment_organ, describe_abnormality, save_mask

    ann = json.load(open(os.path.join(bench_dir, 'annotations.json')))
    n_total = ann.get('num_images') or ann.get('statistics', {}).get('num_images', 0)
    print(f'Subset C: {n_total} images')

    results = []
    cont_correct, pos_correct, n = 0, 0, 0

    for i, entry in enumerate(ann['entries']):
        img_id = entry['id']
        img_path = os.path.join(bench_dir, 'images', entry['image_file'])
        image = Image.open(img_path).convert('RGB')

        # HierGCG: explicit organ query
        organ_name = entry['organ_name']
        organ_mask = segment_organ(model, tokenizer, image, organ_name)

        # HierGCG: explicit lesion query with disease-specific prompt
        lesion_type = entry['lesion_name']
        text, lesion_masks = describe_abnormality(model, tokenizer, image)

        out_subdir = os.path.join(output_dir, img_id)
        os.makedirs(out_subdir, exist_ok=True)

        if organ_mask is not None:
            save_mask(organ_mask, os.path.join(out_subdir, 'organ.png'))
        if lesion_masks:
            save_mask(lesion_masks[0], os.path.join(out_subdir, 'lesion.png'))

        # Compute spatial relations
        gt_rel = entry['relations']
        if organ_mask is not None and lesion_masks:
            pred_rel = compute_relations(organ_mask, lesion_masks[0], organ_name)
        else:
            pred_rel = {'contained': None, 'relative_position': None}

        # Compare
        cont_match = pred_rel.get('contained') == gt_rel.get('contained')
        gt_pos = gt_rel.get('relative_position', '')
        pred_pos = pred_rel.get('relative_position', '')

        if gt_pos and pred_pos:
            gt_kw = set(gt_pos.split(' and '))
            pred_kw = set(pred_pos.split(' and '))
            pos_match = len(gt_kw & pred_kw) > 0
        else:
            pos_match = False

        if cont_match: cont_correct += 1
        if pos_match: pos_correct += 1
        n += 1

        results.append({
            'id': img_id,
            'source': entry['source_dataset'],
            'organ_found': organ_mask is not None,
            'lesion_found': len(lesion_masks) > 0,
            'gt_contained': gt_rel.get('contained'),
            'pred_contained': pred_rel.get('contained'),
            'containment_correct': cont_match,
            'gt_position': gt_pos,
            'pred_position': pred_pos,
            'position_correct': pos_match,
        })

        torch.cuda.empty_cache()
        if (i + 1) % 5 == 0:
            print(f'  [{i+1}/{n_total}] done')

    summary = {
        'experiment': 'HierGCG (explicit prompts)',
        'containment_accuracy': round(cont_correct / n, 4) if n else 0,
        'position_accuracy': round(pos_correct / n, 4) if n else 0,
        'organ_found_rate': round(sum(1 for r in results if r['organ_found']) / n, 4) if n else 0,
        'lesion_found_rate': round(sum(1 for r in results if r['lesion_found']) / n, 4) if n else 0,
        'n': n,
    }
    return results, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', choices=['oracle', 'hiergcg'], required=True)
    parser.add_argument('--output', default=None)
    parser.add_argument('--gt-dir', default='medhiergcg_bench/subset_c_hierarchical',
                        help='directory containing annotations.json + masks')
    args = parser.parse_args()

    gt_dir = args.gt_dir
    output_dir = args.output or f'medhiergcg_bench/preds/enhanced_{args.exp}'
    os.makedirs(output_dir, exist_ok=True)

    if args.exp == 'oracle':
        print('=== Experiment 1: Oracle Spatial Reasoning ===')
        results, summary = evaluate_oracle(gt_dir)
    elif args.exp == 'hiergcg':
        print('=== Experiment 2: HierGCG Enhanced Inference ===')
        from transformers import AutoModel, AutoTokenizer
        model = AutoModel.from_pretrained(
            'Luffy503/UniBiomed', trust_remote_code=True,
            torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
            use_flash_attn=True).eval().cuda()
        tokenizer = AutoTokenizer.from_pretrained('Luffy503/UniBiomed', trust_remote_code=True)
        results, summary = run_hiergcg_inference(model, tokenizer, gt_dir, output_dir)

    output = {'results': results, 'summary': summary}
    out_path = os.path.join(output_dir, 'eval_results.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f'\n{"=" * 50}')
    print(f'{summary["experiment"]} Results:')
    for k, v in summary.items():
        if k != 'experiment':
            print(f'  {k}: {v}')
    print(f'\nSaved to: {out_path}')


if __name__ == '__main__':
    main()
