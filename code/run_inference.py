"""
Run HierGCG inference on evaluation subsets, generating prediction masks.

For Subset A: per-organ segmentation
For Subset B: lesion detection
For Subset C: organ + lesion + spatial relations

Usage:
  python run_inference.py --subset a --output preds/subset_a
  python run_inference.py --subset b --output preds/subset_b
  python run_inference.py --subset c --output preds/subset_c
"""
import os, sys, json, argparse, torch, numpy as np, re
from PIL import Image

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def load_model():
    from transformers import AutoModel, AutoTokenizer
    print('Loading UniBiomed 1B...')
    model = AutoModel.from_pretrained(
        'Luffy503/UniBiomed', trust_remote_code=True,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        use_flash_attn=True).eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained('Luffy503/UniBiomed', trust_remote_code=True)
    print('Model ready.')
    return model, tokenizer


def segment_organ(model, tokenizer, image, organ_name):
    """Segment a single organ, return binary mask or None."""
    pred = model.predict_forward(
        image=image,
        text=f'<image>Please segment {organ_name}.',
        tokenizer=tokenizer)
    raw = pred['prediction']
    if '[SEG]' not in raw:
        return None
    masks = pred.get('prediction_masks', [])
    for m in masks:
        if isinstance(m, np.ndarray) and m.ndim >= 2:
            mask = m[0] if m.ndim == 3 else m
            if int(mask.sum()) > 50:
                return mask
    return None


def describe_abnormality(model, tokenizer, image):
    """Get lesion description + mask."""
    pred = model.predict_forward(
        image=image,
        text=('<image>Could you describe the abnormality in this image? '
              'Please highlight the region with interleaved segmentation masks.'),
        tokenizer=tokenizer)
    raw = pred['prediction']
    if '<|assistant|' in raw:
        raw = raw.split('<|assistant|')[-1]
    clean = re.sub(r'<.*?>', '', raw).replace('[SEG]', '').strip()
    clean = ' '.join(clean.split())
    masks = []
    for m in pred.get('prediction_masks', []):
        if isinstance(m, np.ndarray) and m.ndim >= 2:
            mask = m[0] if m.ndim == 3 else m
            if int(mask.sum()) > 50:
                masks.append(mask)
    return clean, masks


def save_mask(mask, path):
    """Save binary mask as PNG."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    binary = ((mask > 0).astype(np.uint8)) * 255
    Image.fromarray(binary).save(path)


def run_subset_a(model, tokenizer, bench_dir, output_dir):
    """Subset A: per-organ segmentation."""
    ann = json.load(open(os.path.join(bench_dir, 'annotations.json')))
    print(f'\nSubset A: {ann["num_images"]} images')

    for i, entry in enumerate(ann['entries']):
        img_id = entry['id']
        img_path = os.path.join(bench_dir, 'images', entry['image_file'])
        image = Image.open(img_path).convert('RGB')
        out_subdir = os.path.join(output_dir, img_id)
        os.makedirs(out_subdir, exist_ok=True)

        for organ in entry['organs']:
            organ_name = organ['name']
            safe_name = organ_name.replace(' ', '_')
            mask = segment_organ(model, tokenizer, image, organ_name)
            if mask is not None:
                save_mask(mask, os.path.join(out_subdir, f'{safe_name}.png'))

        torch.cuda.empty_cache()
        if (i + 1) % 10 == 0:
            print(f'  [{i+1}/{ann["num_images"]}] done')


def run_subset_b(model, tokenizer, bench_dir, output_dir):
    """Subset B: lesion detection."""
    ann = json.load(open(os.path.join(bench_dir, 'annotations.json')))
    print(f'\nSubset B: {ann["num_images"]} images')

    results = []
    for i, entry in enumerate(ann['entries']):
        img_id = entry['id']
        img_path = os.path.join(bench_dir, 'images', entry['image_file'])
        image = Image.open(img_path).convert('RGB')
        out_subdir = os.path.join(output_dir, img_id)
        os.makedirs(out_subdir, exist_ok=True)

        text, masks = describe_abnormality(model, tokenizer, image)
        if masks:
            save_mask(masks[0], os.path.join(out_subdir, 'lesion.png'))

        results.append({'id': img_id, 'text': text, 'n_masks': len(masks)})
        torch.cuda.empty_cache()
        if (i + 1) % 10 == 0:
            print(f'  [{i+1}/{ann["num_images"]}] done')

    with open(os.path.join(output_dir, 'predictions.json'), 'w') as f:
        json.dump(results, f, indent=2)


def run_subset_c(model, tokenizer, bench_dir, output_dir):
    """Subset C: organ + lesion + spatial relations."""
    ann = json.load(open(os.path.join(bench_dir, 'annotations.json')))
    n = ann.get('num_images') or ann.get('statistics', {}).get('num_images', 0)
    print(f'\nSubset C: {n} images')

    results = []
    for i, entry in enumerate(ann['entries']):
        img_id = entry['id']
        img_path = os.path.join(bench_dir, 'images', entry['image_file'])
        image = Image.open(img_path).convert('RGB')
        out_subdir = os.path.join(output_dir, img_id)
        os.makedirs(out_subdir, exist_ok=True)

        # Segment organ
        organ_name = entry['organ_name']
        organ_mask = segment_organ(model, tokenizer, image, organ_name)
        if organ_mask is not None:
            save_mask(organ_mask, os.path.join(out_subdir, 'organ.png'))

        # Detect lesion
        text, lesion_masks = describe_abnormality(model, tokenizer, image)
        if lesion_masks:
            save_mask(lesion_masks[0], os.path.join(out_subdir, 'lesion.png'))

        results.append({
            'id': img_id,
            'organ_found': organ_mask is not None,
            'lesion_found': len(lesion_masks) > 0,
            'text': text,
        })
        torch.cuda.empty_cache()
        if (i + 1) % 5 == 0:
            print(f'  [{i+1}/{n}] done')

    with open(os.path.join(output_dir, 'predictions.json'), 'w') as f:
        json.dump(results, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subset', choices=['a', 'b', 'c'], required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    bench_map = {
        'a': 'medhiergcg_bench/subset_a_organ_seg',
        'b': 'medhiergcg_bench/subset_b_lesion',
        'c': 'medhiergcg_bench/subset_c_hierarchical',
    }
    bench_dir = bench_map[args.subset]
    os.makedirs(args.output, exist_ok=True)

    model, tokenizer = load_model()

    if args.subset == 'a':
        run_subset_a(model, tokenizer, bench_dir, args.output)
    elif args.subset == 'b':
        run_subset_b(model, tokenizer, bench_dir, args.output)
    elif args.subset == 'c':
        run_subset_c(model, tokenizer, bench_dir, args.output)

    print(f'\n✅ Predictions saved to {args.output}/')


if __name__ == '__main__':
    main()
