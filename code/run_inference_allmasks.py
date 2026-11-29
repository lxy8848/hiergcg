"""Re-run L2 / Subset-C lesion inference, persisting ALL returned masks.

Reason for this script (PESM revision, item P0-2):
`run_inference.py` saves only `masks[0]` per image (lines 118 and 152), so the
multi-mask outputs of the L2 query could not be evaluated with standard
one-to-one matching.  This script keeps every parseable mask returned by the
abnormality-description query, so that:

  * recall/precision/F1 can be recomputed over the complete prediction set
    (an unmatched mask is a false positive; the best-matching one may be a TP);
  * the L3 relation evaluation can report both the "first produced mask" rule
    (the original, pipeline-level rule) and a "best-IoU" sensitivity variant.

Model, prompt, dtype, preprocessing and decoding are identical to
`run_inference.py`; only the persistence of masks differs.

Layout written per image:
    <output>/<id>/mask_0.png, mask_1.png, ...
    <output>/<id>/organ.png            (subset c only)
    <output>/predictions.json          aggregated n_masks + text
"""
import os, sys, json, argparse, torch, numpy as np, re
from PIL import Image

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def load_model():
    from transformers import AutoModel, AutoTokenizer
    print('Loading UniBiomed 1B...', flush=True)
    model = AutoModel.from_pretrained(
        'Luffy503/UniBiomed', trust_remote_code=True,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        use_flash_attn=True).eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained('Luffy503/UniBiomed', trust_remote_code=True)
    print('Model ready.', flush=True)
    return model, tokenizer


def segment_organ(model, tokenizer, image, organ_name):
    pred = model.predict_forward(
        image=image,
        text=f'<image>Please segment {organ_name}.',
        tokenizer=tokenizer)
    raw = pred['prediction']
    if '[SEG]' not in raw:
        return None
    for m in pred.get('prediction_masks', []):
        if isinstance(m, np.ndarray) and m.ndim >= 2:
            mask = m[0] if m.ndim == 3 else m
            if int(mask.sum()) > 50:
                return mask
    return None


def describe_abnormality(model, tokenizer, image):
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
    os.makedirs(os.path.dirname(path), exist_ok=True)
    binary = ((mask > 0).astype(np.uint8)) * 255
    Image.fromarray(binary).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', required=True, help='benchmark split directory')
    ap.add_argument('--output', required=True)
    ap.add_argument('--mode', choices=['l2', 'hier'], required=True,
                    help='l2 = lesion only (Subset B); hier = organ + lesion (Subset C)')
    ap.add_argument('--limit', type=int, default=0, help='only first N images (smoke test)')
    args = ap.parse_args()

    ann = json.load(open(os.path.join(args.bench, 'annotations.json')))
    entries = ann['entries'][:args.limit] if args.limit else ann['entries']
    print(f'{len(entries)} images | mode={args.mode}', flush=True)

    model, tokenizer = load_model()
    results = []

    for i, entry in enumerate(entries):
        img_id = entry['id']
        image = Image.open(os.path.join(args.bench, 'images', entry['image_file'])).convert('RGB')
        out_subdir = os.path.join(args.output, img_id)
        os.makedirs(out_subdir, exist_ok=True)

        organ_found = None
        if args.mode == 'hier':
            organ_mask = segment_organ(model, tokenizer, image, entry['organ_name'])
            organ_found = organ_mask is not None
            if organ_found:
                save_mask(organ_mask, os.path.join(out_subdir, 'organ.png'))

        text, masks = describe_abnormality(model, tokenizer, image)
        for k, m in enumerate(masks):
            save_mask(m, os.path.join(out_subdir, f'mask_{k}.png'))

        rec = {'id': img_id, 'text': text, 'n_masks': len(masks)}
        if organ_found is not None:
            rec['organ_found'] = organ_found
        results.append(rec)

        torch.cuda.empty_cache()
        print(f'  [{i+1}/{len(entries)}] {img_id} n_masks={len(masks)}', flush=True)

    with open(os.path.join(args.output, 'predictions.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nSaved to {args.output}/', flush=True)


if __name__ == '__main__':
    main()
