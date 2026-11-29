"""Measure per-query inference latency for the cost/quality trade-off (PESM P1-4.4).

Times the same two query types used in the benchmark on a small sample, with one
warm-up query discarded.  Reports mean/median seconds per call, so that the
per-image cost of each configuration can be derived from its query count:

    Subset C (hierarchical): 1 organ query + 1 lesion query per image
    Subset A (per-organ)   : 1 query per annotated instance
    One-shot baseline      : 1 query per image

Usage:
    python medhiergcg_bench/time_latency.py --bench medhiergcg_bench/subset_c_expanded --n 3
"""
import os, sys, json, time, argparse, statistics
import torch
from PIL import Image

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def load_model():
    from transformers import AutoModel, AutoTokenizer
    t0 = time.time()
    model = AutoModel.from_pretrained(
        'Luffy503/UniBiomed', trust_remote_code=True,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        use_flash_attn=True).eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained('Luffy503/UniBiomed', trust_remote_code=True)
    print(f'model loaded in {time.time()-t0:.1f}s', flush=True)
    return model, tokenizer


def timed(model, tokenizer, image, prompt):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    _ = model.predict_forward(image=image, text=prompt, tokenizer=tokenizer)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', default='medhiergcg_bench/subset_c_expanded')
    ap.add_argument('--n', type=int, default=3)
    ap.add_argument('--out', default='medhiergcg_bench/preds/latency.json')
    args = ap.parse_args()

    ann = json.load(open(os.path.join(args.bench, 'annotations.json')))
    entries = ann['entries'][:args.n]

    model, tokenizer = load_model()

    # warm-up (first call includes kernel autotuning / cache allocation)
    img0 = Image.open(os.path.join(args.bench, 'images', entries[0]['image_file'])).convert('RGB')
    t_warm = timed(model, tokenizer, img0, '<image>Please segment brain.')
    print(f'warm-up: {t_warm:.2f}s', flush=True)

    organ_t, lesion_t = [], []
    for e in entries:
        img = Image.open(os.path.join(args.bench, 'images', e['image_file'])).convert('RGB')
        organ_t.append(timed(model, tokenizer, img, f'<image>Please segment {e["organ_name"]}.'))
        lesion_t.append(timed(model, tokenizer, img,
                              '<image>Could you describe the abnormality in this image? '
                              'Please highlight the region with interleaved segmentation masks.'))
        print(f'  {e["id"]}: organ {organ_t[-1]:.2f}s  lesion {lesion_t[-1]:.2f}s', flush=True)
        torch.cuda.empty_cache()

    allt = organ_t + lesion_t
    out = {
        'n_images': len(entries),
        'warmup_s': round(t_warm, 2),
        'organ_query_s': [round(x, 2) for x in organ_t],
        'lesion_query_s': [round(x, 2) for x in lesion_t],
        'mean_per_call_s': round(statistics.mean(allt), 2),
        'median_per_call_s': round(statistics.median(allt), 2),
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        'gpu_mem_gb': round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        if torch.cuda.is_available() else None,
        'dtype': 'bfloat16',
    }
    json.dump(out, open(args.out, 'w'), indent=2)
    print(f"\nmean per call: {out['mean_per_call_s']}s | median: {out['median_per_call_s']}s")
    print(f"GPU: {out['gpu']} ({out['gpu_mem_gb']} GB), {out['dtype']}")
    print('saved ->', args.out)


if __name__ == '__main__':
    main()
