"""
MedSAM2 baseline for Subset C (L3 spatial reasoning).

Pipeline: MedSAM2 (GT-box prompt) segments organ + lesion, then the SAME
deterministic L3 operator (compute_relations) is applied. This isolates the
contribution of a strong medical segmentation backbone given perfect
localization hints, versus UniBiomed's MLLM segmentation.

NOTE on prompt: MedSAM2 is prompt-based (no text encoder). We use the GT mask
bounding box as the box prompt for BOTH organ and lesion, so this baseline
measures segmentation quality under perfect localization -- a segmentation
upper bound. It does NOT include LLM-based spatial reasoning (the L3 operator
is the deterministic geometric operator, shared with HierGCG).

Runs in the UniBiomed conda env (torch 2.3.1+cu121). iopath is stubbed (its
g_pathmgr.open is only used for loading a standalone pretrained backbone,
never called at inference time).

Usage:
  python medhiergcg_bench/run_baseline_medsam2.py            # full run
  python medhiergcg_bench/run_baseline_medsam2.py --limit 3  # smoke test
"""
import os, sys, json, argparse, types
import numpy as np
from PIL import Image

MEDSAM2_ROOT = '/home/lxy/code/MedSAM2-main'
sys.path.insert(0, MEDSAM2_ROOT)

# --- stub iopath (avoid installing portalocker/iopath) ---
class _PathMgr:
    @staticmethod
    def open(path, *a, **k):
        return open(path, *a, **k)

def _stub_iopath():
    if 'iopath' in sys.modules:
        return
    iopath = types.ModuleType('iopath')
    common = types.ModuleType('iopath.common')
    file_io = types.ModuleType('iopath.common.file_io')
    file_io.g_pathmgr = _PathMgr()
    sys.modules['iopath'] = iopath
    sys.modules['iopath.common'] = common
    sys.modules['iopath.common.file_io'] = file_io

_stub_iopath()

import torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

BENCH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BENCH)
from eval_oracle import compute_relations, load_mask  # noqa: E402
from run_inference import save_mask  # noqa: E402


def mask_bbox(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)  # XYXY


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=None, help='only process first N images')
    parser.add_argument('--output', default=os.path.join(BENCH, 'preds', 'baseline_medsam2'))
    parser.add_argument('--checkpoint', default=os.path.join(MEDSAM2_ROOT, 'checkpoints', 'MedSAM2_latest.pt'))
    parser.add_argument('--cfg', default='configs/sam2.1_hiera_t512.yaml')
    args = parser.parse_args()

    gt_dir = os.path.join(BENCH, 'subset_c_hierarchical')
    ann = json.load(open(os.path.join(gt_dir, 'annotations.json')))
    entries = ann['entries'][:args.limit] if args.limit else ann['entries']
    os.makedirs(args.output, exist_ok=True)
    print(f'Subset C: {len(entries)} images (MedSAM2 + GT-box prompt)')

    model = build_sam2(args.cfg, args.checkpoint, device='cuda')
    predictor = SAM2ImagePredictor(model)
    print('MedSAM2 ready.')

    results = []
    cont_correct = pos_correct = 0

    for i, entry in enumerate(entries):
        img_id = entry['id']
        img = np.array(Image.open(os.path.join(gt_dir, 'images', entry['image_file'])).convert('RGB'))
        organ_gt = load_mask(os.path.join(gt_dir, 'organ_masks', entry['organ_mask_file']))
        lesion_gt = load_mask(os.path.join(gt_dir, 'lesion_masks', entry['lesion_mask_file']))

        predictor.set_image(img)

        # organ
        obox = mask_bbox(organ_gt)
        organ_mask = None
        if obox is not None:
            m, s, _ = predictor.predict(box=obox, multimask_output=False)
            organ_mask = m[0]

        # lesion
        lbox = mask_bbox(lesion_gt)
        lesion_mask = None
        if lbox is not None:
            m, s, _ = predictor.predict(box=lbox, multimask_output=False)
            lesion_mask = m[0]

        out_subdir = os.path.join(args.output, img_id)
        os.makedirs(out_subdir, exist_ok=True)
        if organ_mask is not None:
            save_mask(organ_mask, os.path.join(out_subdir, 'organ.png'))
        if lesion_mask is not None:
            save_mask(lesion_mask, os.path.join(out_subdir, 'lesion.png'))

        gt_rel = entry['relations']
        if organ_mask is not None and lesion_mask is not None:
            pred_rel = compute_relations(organ_mask, lesion_mask, entry['organ_name'])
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
        'experiment': 'MedSAM2 (GT-box prompt) + L3 operator',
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
