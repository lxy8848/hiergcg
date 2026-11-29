"""Reconstruct the Subset C candidate flow for the PESM revision (T2.1).

`build_subset_c_v2.py` did not log why candidate images were rejected, so the
manuscript could not report how the final 100 images were selected.  This script
replays the *exact* sampling path of that script -- same seed (789), same list
orders, same sequence of random.shuffle calls, same order of validity checks --
and counts the candidates examined and the reason each one was skipped.

Output: medhiergcg_bench/subset_c_expanded/candidate_flow.json
        (+ a printable table)

Validation: the script also reports, for each selected image, whether its pixel
content matches the image stored in subset_c_expanded/images/<idx>.png.  A full
match confirms that the replayed flow is the one that produced the benchmark.
"""
import json, os, random, argparse
import numpy as np
from PIL import Image
from scipy import ndimage

random.seed(789)          # must happen before any shuffle, as in build_subset_c_v2
DATA_ROOT = 'data/Biomed'


def derive_organ_mask(image_array, modality):
    gray = image_array
    if gray.ndim == 3:
        gray = gray.mean(axis=2)
    gray = gray.astype(np.float32)
    if modality == 'CT-lung':
        threshold = np.percentile(gray[gray < np.percentile(gray, 80)], 50)
        organ_mask = (gray < threshold) & (gray > 10)
    elif modality == 'MRI-brain':
        threshold = np.percentile(gray, 30)
        organ_mask = gray > threshold
    else:
        threshold = np.percentile(gray, 40)
        organ_mask = gray > threshold
    organ_mask = ndimage.binary_fill_holes(organ_mask)
    labeled, num = ndimage.label(organ_mask)
    if num > 1:
        sizes = ndimage.sum(organ_mask, labeled, range(1, num + 1))
        top_ids = np.argsort(sizes)[-2:] + 1
        organ_mask = np.isin(labeled, top_ids)
    return organ_mask.astype(np.uint8)


def flow_covid(per_dataset):
    ds = os.path.join(DATA_ROOT, 'COVID-19_CT/COVID-19_CT')
    ann = json.load(open(os.path.join(ds, 'test.json')))
    by_img = {}
    for a in ann['annotations']:
        by_img.setdefault(a['image_id'], []).append(a)
    candidates = [img for img in ann['images'] if img['id'] in by_img]
    random.shuffle(candidates)

    c = dict(dataset='COVID-19_CT', candidates=len(candidates), examined=0,
             skip_image_missing=0, skip_mask_missing=0,
             skip_lesion_small=0, skip_organ_small=0, accepted=0, selected=[])
    for img_info in candidates:
        if c['accepted'] >= per_dataset:
            break
        c['examined'] += 1
        img_path = os.path.join(ds, 'test', img_info['file_name'])
        if not os.path.exists(img_path):
            c['skip_image_missing'] += 1
            continue
        img = np.array(Image.open(img_path).convert('L'))
        a = by_img[img_info['id']][0]
        mask_path = os.path.join(ds, 'test_mask', a['mask_file'])
        if not os.path.exists(mask_path):
            c['skip_mask_missing'] += 1
            continue
        lesion = np.array(Image.open(mask_path))
        if lesion.ndim == 3:
            lesion = lesion[:, :, 0]
        organ = derive_organ_mask(img, 'CT-lung')
        o_px, l_px = int((organ > 0).sum()), int((lesion > 0).sum())
        ok = not (o_px < 1000 or l_px < 100)
        c.setdefault('examined_stats', []).append(
            {'file': img_info['file_name'], 'organ_px': o_px, 'lesion_px': l_px, 'accepted': ok})
        if not ok:
            if o_px < 1000:
                c['skip_organ_small'] += 1
            else:
                c['skip_lesion_small'] += 1
            continue
        c['accepted'] += 1
        c['selected'].append({'file': img_info['file_name'],
                              'organ_px': int((organ > 0).sum()),
                              'lesion_px': int((lesion > 0).sum())})
    return c


def flow_lgg(per_dataset):
    ds = os.path.join(DATA_ROOT, 'LGG/LGG')
    ann = json.load(open(os.path.join(ds, 'test.json')))
    by_img = {}
    for a in ann['annotations']:
        by_img.setdefault(a['image_id'], []).append(a)
    candidates = [img for img in ann['images'] if img['id'] in by_img]
    random.shuffle(candidates)

    c = dict(dataset='LGG', candidates=len(candidates), examined=0,
             skip_image_missing=0, skip_mask_missing=0,
             skip_lesion_small=0, skip_organ_small=0, accepted=0, selected=[])
    for img_info in candidates:
        if c['accepted'] >= per_dataset:
            break
        c['examined'] += 1
        img_path = os.path.join(ds, 'test', img_info['file_name'])
        if not os.path.exists(img_path):
            c['skip_image_missing'] += 1
            continue
        img = np.array(Image.open(img_path).convert('L'))
        img_anns = by_img.get(img_info['id'], [])
        if not img_anns:
            continue
        a = img_anns[0]
        mask_path = os.path.join(ds, 'test_mask', a['mask_file'])
        if not os.path.exists(mask_path):
            c['skip_mask_missing'] += 1
            continue
        lesion = np.array(Image.open(mask_path))
        if lesion.ndim == 3:
            lesion = lesion[:, :, 0]
        organ = derive_organ_mask(img, 'MRI-brain')
        o_px, l_px = int((organ > 0).sum()), int((lesion > 0).sum())
        ok = not (l_px < 100 or o_px < 1000)
        c.setdefault('examined_stats', []).append(
            {'file': img_info['file_name'], 'organ_px': o_px, 'lesion_px': l_px, 'accepted': ok})
        if l_px < 100:
            c['skip_lesion_small'] += 1
            continue
        if o_px < 1000:
            c['skip_organ_small'] += 1
            continue
        c['accepted'] += 1
        c['selected'].append({'file': img_info['file_name'],
                              'organ_px': int((organ > 0).sum()),
                              'lesion_px': int((lesion > 0).sum())})
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-dataset', type=int, default=50)
    ap.add_argument('--bench', default='medhiergcg_bench/subset_c_expanded')
    args = ap.parse_args()

    covid = flow_covid(args.per_dataset)
    lgg = flow_lgg(args.per_dataset)

    # validation: does the replayed selection reproduce the stored images?
    ann = json.load(open(os.path.join(args.bench, 'annotations.json')))
    stored = {e['id']: e for e in ann['entries']}
    match = mismatch = 0
    for i, e in enumerate(ann['entries']):
        src = covid['selected'] + lgg['selected']
        if i >= len(src):
            break
        pass
    # compare stored images against the source files listed in `selected`
    order = covid['selected'] + lgg['selected']
    for i, sel in enumerate(order):
        idx = f'{i+1:04d}'
        p = os.path.join(args.bench, 'images', f'{idx}.png')
        if not os.path.exists(p):
            continue
        # source path depends on dataset
        ds_dir = ('COVID-19_CT/COVID-19_CT' if i < len(covid['selected']) else 'LGG/LGG')
        sp = os.path.join(DATA_ROOT, ds_dir, 'test', sel['file'])
        if os.path.exists(sp):
            a1 = np.array(Image.open(sp).convert('L'))
            a2 = np.array(Image.open(p).convert('L'))
            if a1.shape == a2.shape and np.array_equal(a1, a2):
                match += 1
            else:
                mismatch += 1
    print(f'\nValidation: stored images matching the replayed selection: {match} match / {mismatch} mismatch')

    out = {'per_dataset': args.per_dataset, 'seed': 789,
           'covid': covid, 'lgg': lgg, 'validation': {'match': match, 'mismatch': mismatch}}
    dest = os.path.join(args.bench, 'candidate_flow.json')
    json.dump(out, open(dest, 'w'), indent=2)

    print(f"\n{'dataset':14s} {'cand':>5s} {'exam':>5s} {'img_miss':>8s} {'mask_miss':>9s} "
          f"{'lesion<100':>10s} {'organ<1000':>10s} {'accepted':>8s}")
    for c in (covid, lgg):
        print(f"{c['dataset']:14s} {c['candidates']:5d} {c['examined']:5d} {c['skip_image_missing']:8d} "
              f"{c['skip_mask_missing']:9d} {c['skip_lesion_small']:10d} {c['skip_organ_small']:10d} "
              f"{c['accepted']:8d}")
    print('\nIncluded vs excluded candidates (examined only):')
    for c in (covid, lgg):
        st = c.get('examined_stats', [])
        inc = [x for x in st if x['accepted']]
        exc = [x for x in st if not x['accepted']]
        if not exc:
            print(f"  {c['dataset']}: included n={len(inc)}, no exclusions among examined candidates")
            continue
        mi = lambda v: float(np.median(v)) if v else float('nan')
        print(f"  {c['dataset']}: included n={len(inc)} vs excluded n={len(exc)}")
        print(f"    organ px   median {mi([x['organ_px'] for x in inc]):9.0f} vs {mi([x['organ_px'] for x in exc]):9.0f}")
        print(f"    lesion px  median {mi([x['lesion_px'] for x in inc]):9.0f} vs {mi([x['lesion_px'] for x in exc]):9.0f}")
        print(f"    lesion/organ area ratio median {mi([x['lesion_px']/max(1,x['organ_px']) for x in inc]):.4f} vs {mi([x['lesion_px']/max(1,x['organ_px']) for x in exc]):.4f}")
    print('\nsaved ->', dest)


if __name__ == '__main__':
    main()
