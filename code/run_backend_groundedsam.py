"""
Second MLLM backend for P1-1 (CMIG roadmap): Grounded-SAM.

The HierGCG paper runs its L1 (per-organ) / L2 (lesion) / L3 (deterministic
relation) pipeline with UniBiomed-1B (a single-stage SA2VA MLLM: SAM2 + LLM).
The CMIG roadmap asks for a SECOND text-grounded segmentation backend to show
the training-free composition layer is not UniBiomed-specific prompt
engineering.

This script runs a different, two-stage text-grounded segmentation backend on
the SAME 100-image main set (`subset_c_expanded`):

    GroundingDINO-tiny  (zero-shot text -> bounding box)
        ->  SAM2-hiera-large  (bounding box -> pixel mask)

Both stages are text-promptable, matching the paper's text-query paradigm.
Prompts are translated 1:1 from UniBiomed's:

    L1 organ:  UniBiomed "Please segment <organ>."  ->  GroundingDINO "<organ>."
    L2 lesion: UniBiomed "describe the abnormality..." ->  GroundingDINO "lesion."

The SAME deterministic L3 operator (compute_relations, tau=0.3) is applied to
the produced masks, so Organ Det. / Lesion Det. / ContAcc / E2E are directly
comparable to the HierGCG and Flat-GCG rows in the paper's main table.

Usage:
  python medhiergcg_bench/run_backend_groundedsam.py --limit 3   # smoke test
  python medhiergcg_bench/run_backend_groundedsam.py             # full 100 images
"""
import os, sys, json, argparse
import numpy as np
from PIL import Image

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
BENCH = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(BENCH, '..')
sys.path.insert(0, REPO)
sys.path.insert(0, BENCH)

import torch

# --- Skip GroundingDINO's custom deformable-attn CUDA kernel compile ---
# (host gcc > 12 breaks the nvcc build; the pure-PyTorch fallback is used).
import transformers.models.grounding_dino.modeling_grounding_dino as _gd  # noqa: E402


class _DummyMSDA:
    pass


_gd.MultiScaleDeformableAttention = _DummyMSDA  # sentinel -> skip load_cuda_kernels()

from eval_oracle import compute_relations, load_mask  # noqa: E402
from run_inference import save_mask  # noqa: E402

GD_MODEL_ID = 'IDEA-Research/grounding-dino-tiny'
SAM2_CFG = 'sam2_hiera_l.yaml'
SAM2_CKPT = os.path.join(REPO, 'pretrained', 'sam2_hiera_large.pt')


def load_grounding_dino():
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, AutoConfig
    config = AutoConfig.from_pretrained(GD_MODEL_ID, disable_custom_kernels=True)
    processor = AutoProcessor.from_pretrained(GD_MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        GD_MODEL_ID, config=config).eval().cuda()
    return model, processor


def load_sam2():
    import third_parts.sam2  # noqa: F401  (registers hydra config search path)
    from third_parts.sam2.build_sam import build_sam2
    from third_parts.sam2.sam2_image_predictor import SAM2ImagePredictor
    model = build_sam2(SAM2_CFG, SAM2_CKPT, device='cuda')
    return SAM2ImagePredictor(model)


def ground_top_box(gd_model, processor, image, text, box_threshold=0.25, text_threshold=0.20):
    """GroundingDINO text -> top-scoring box (XYXY pixel coords) or None."""
    inputs = processor(images=image, text=text, return_tensors='pt').to('cuda')
    with torch.no_grad():
        outputs = gd_model(**inputs)
    h, w = image.size[1], image.size[0]  # PIL size = (W, H)
    result = processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids,
        box_threshold=box_threshold, text_threshold=text_threshold,
        target_sizes=[(h, w)])[0]
    if len(result['scores']) == 0:
        return None
    top = int(result['scores'].argmax())
    box = result['boxes'][top].cpu().numpy().astype(np.float32)  # [x0, y0, x1, y1]
    return box


def box_to_mask(sam2_predictor, image_np, box):
    """SAM2 box -> binary mask (or None if empty/degenerate)."""
    if box is None:
        return None
    masks, scores, _ = sam2_predictor.predict(box=box, multimask_output=False)
    m = masks[0]
    if int((m > 0).sum()) <= 50:
        return None
    return m


def _eval_entry(img_id, entry, organ_mask, lesion_mask, organ_name, gt_rel):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--gt-dir', default=os.path.join(BENCH, 'subset_c_expanded'))
    parser.add_argument('--output', default=os.path.join(BENCH, 'preds', 'backend_groundedsam'))
    parser.add_argument('--lesion-text', default='lesion.',
                        help='generic grounding noun for the L2 lesion query')
    args = parser.parse_args()

    ann = json.load(open(os.path.join(args.gt_dir, 'annotations.json')))
    entries = ann['entries'][:args.limit] if args.limit else ann['entries']
    os.makedirs(args.output, exist_ok=True)
    print(f'Subset C main set ({args.gt_dir}): {len(entries)} images '
          f'(Grounded-SAM second backend)')

    gd_model, processor = load_grounding_dino()
    sam2_predictor = load_sam2()
    print('Grounded-SAM ready (GroundingDINO-tiny -> SAM2-hiera-large).')

    results = []
    for i, entry in enumerate(entries):
        img_id = entry['id']
        image = Image.open(os.path.join(args.gt_dir, 'images', entry['image_file'])).convert('RGB')
        image_np = np.array(image)  # (H, W, 3)
        organ_name = entry['organ_name']

        sam2_predictor.set_image(image_np)

        # L1: organ grounding
        organ_box = ground_top_box(gd_model, processor, image, f'{organ_name}.')
        organ_mask = box_to_mask(sam2_predictor, image_np, organ_box)

        # L2: lesion grounding
        lesion_box = ground_top_box(gd_model, processor, image, args.lesion_text)
        lesion_mask = box_to_mask(sam2_predictor, image_np, lesion_box)

        out_subdir = os.path.join(args.output, img_id)
        os.makedirs(out_subdir, exist_ok=True)
        if organ_mask is not None:
            save_mask(organ_mask, os.path.join(out_subdir, 'organ.png'))
        if lesion_mask is not None:
            save_mask(lesion_mask, os.path.join(out_subdir, 'lesion.png'))

        results.append(_eval_entry(
            img_id, entry, organ_mask, lesion_mask, organ_name, entry['relations']))

        torch.cuda.empty_cache()
        if (i + 1) % 10 == 0:
            print(f'  [{i+1}/{len(entries)}]')

    summary = _summarize('Grounded-SAM (GroundingDINO + SAM2) + L3 operator', results)
    out = {'results': results, 'summary': summary}
    out_path = os.path.join(args.output, 'eval_results.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f'\n===== {summary["experiment"]} =====')
    for k, v in summary.items():
        print(f'  {k}: {v}')
    print(f'Saved to {out_path}')


if __name__ == '__main__':
    main()
