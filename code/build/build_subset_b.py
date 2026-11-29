"""
Build Subset B: Lesion Localization Evaluation Set

Samples from LGG, COVID-19_CT, GlaS, CDD-CESM, UWaterlooSkinCancer.
Each entry: {image, modality, lesion_type, mask, description}

Output: medhiergcg_bench/subset_b_lesion/annotations.json
"""
import json, os, re, random, shutil
import numpy as np
from PIL import Image

random.seed(123)  # different seed from Subset A to avoid overlap

DATA_ROOT = 'data/Biomed'
OUTPUT_DIR = 'medhiergcg_bench/subset_b_lesion'
OUTPUT_IMAGES = os.path.join(OUTPUT_DIR, 'images')
OUTPUT_MASKS = os.path.join(OUTPUT_DIR, 'masks')

# Exclude images already used in Subset A
SUBSET_A_ANN = 'medhiergcg_bench/subset_a_organ_seg/annotations.json'

# ─── Dataset configs ──────────────────────────────────────────────────
# (dataset_path, num_samples, lesion_type, modality)
DATASETS = [
    ('LGG/LGG',                           30, 'brain tumor',     'MRI-brain'),
    ('COVID-19_CT/COVID-19_CT',           25, 'COVID infection',  'CT-lung'),
    ('GlaS/GlaS',                         20, 'gland',            'pathology-colon'),
    ('CDD-CESM/CDD-CESM',                 15, 'breast lesion',    'mammography'),
    ('UWaterlooSkinCancer/UWaterlooSkinCancer', 10, 'skin lesion', 'dermoscopy'),
]


def load_excluded():
    """Load image filenames already used in Subset A to avoid overlap."""
    if not os.path.exists(SUBSET_A_ANN):
        return set()
    data = json.load(open(SUBSET_A_ANN))
    excluded = set()
    for entry in data.get('entries', []):
        excluded.add(entry.get('image_file', ''))
    return excluded


def validate_mask(mask_path, img_size):
    """Validate mask: handle RGBA, check size, check nonzero."""
    if not os.path.exists(mask_path):
        return False, None
    mask = np.array(Image.open(mask_path))
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    if mask.shape != (img_size[1], img_size[0]):
        return False, None
    nonzero = int((mask > 0).sum())
    if nonzero < 100:
        return False, None
    return True, mask


def process_dataset(ds_path, num_samples, lesion_type, modality, excluded_files):
    """Sample images from a lesion dataset."""
    ds_full = os.path.join(DATA_ROOT, ds_path)
    test_json = os.path.join(ds_full, 'test.json')
    if not os.path.exists(test_json):
        print(f'  SKIP {ds_path}: no test.json')
        return []

    ann = json.load(open(test_json))
    images = ann['images']
    annotations = ann['annotations']
    cats = {c['id']: c['name'] for c in ann.get('categories', [])}

    anns_by_img = {}
    for a in annotations:
        anns_by_img.setdefault(a['image_id'], []).append(a)

    # Filter out images already in Subset A
    candidates = []
    for img in images:
        img_file = img['file_name']
        # Check if this image was used in Subset A (by original filename)
        used = False
        for ex in excluded_files:
            if img_file in ex:
                used = True
                break
        if not used and img['id'] in anns_by_img:
            candidates.append(img)

    n = min(num_samples, len(candidates))
    sampled = random.sample(candidates, n) if n > 0 else []
    print(f'  {ds_path}: {len(images)} imgs, {len(candidates)} available, sampled {len(sampled)}')

    entries = []
    for img_info in sampled:
        img_id = img_info['id']
        img_file = img_info['file_name']
        img_path = os.path.join(ds_full, 'test', img_file)

        if not os.path.exists(img_path):
            continue

        img = Image.open(img_path)
        img_size = img.size

        # Get first valid annotation (lesion mask)
        for a in anns_by_img.get(img_id, []):
            mask_file = a.get('mask_file', '')
            if not mask_file:
                continue
            mask_path = os.path.join(ds_full, 'test_mask', mask_file)

            valid, mask = validate_mask(mask_path, img_size)
            if not valid:
                continue

            # Extract lesion description
            sentences = a.get('sentences', [])
            description = sentences[0].get('raw', lesion_type) if sentences else lesion_type

            entries.append({
                'source_dataset': ds_path.split('/')[0],
                'original_image': img_file,
                'image_path': img_path,
                'mask_path': mask_path,
                'mask_file_original': mask_file,
                'modality': modality,
                'lesion_type': lesion_type,
                'description': description,
                'image_size': list(img_size),
                'lesion_area_px': int((mask > 0).sum()),
            })
            break  # one lesion per image

    return entries


def main():
    os.makedirs(OUTPUT_IMAGES, exist_ok=True)
    os.makedirs(OUTPUT_MASKS, exist_ok=True)

    excluded = load_excluded()
    print(f'Excluded {len(excluded)} images from Subset A\n')

    all_entries = []
    for ds_path, n, lesion_type, modality in DATASETS:
        print(f'Processing {ds_path}...')
        entries = process_dataset(ds_path, n, lesion_type, modality, excluded)
        all_entries.extend(entries)

    print(f'\n{"=" * 60}')
    print(f'Total sampled: {len(all_entries)} images')

    # Copy and index
    print('Copying images and masks...')
    final_entries = []
    for i, entry in enumerate(all_entries):
        idx = f'{i+1:04d}'
        dst_img = f'{idx}.png'
        dst_mask = f'{idx}_lesion.png'

        shutil.copy2(entry['image_path'], os.path.join(OUTPUT_IMAGES, dst_img))
        shutil.copy2(entry['mask_path'], os.path.join(OUTPUT_MASKS, dst_mask))

        final_entries.append({
            'id': idx,
            'image_file': dst_img,
            'mask_file': dst_mask,
            'source_dataset': entry['source_dataset'],
            'modality': entry['modality'],
            'lesion_type': entry['lesion_type'],
            'description': entry['description'],
            'image_size': entry['image_size'],
            'lesion_area_px': entry['lesion_area_px'],
        })

    # Statistics
    stats = {
        'by_dataset': {},
        'by_modality': {},
        'by_lesion_type': {},
        'total_lesions': len(final_entries),
        'avg_lesion_area': round(
            sum(e['lesion_area_px'] for e in final_entries) / max(len(final_entries), 1)),
    }
    for e in final_entries:
        stats['by_dataset'][e['source_dataset']] = stats['by_dataset'].get(e['source_dataset'], 0) + 1
        stats['by_modality'][e['modality']] = stats['by_modality'].get(e['modality'], 0) + 1
        stats['by_lesion_type'][e['lesion_type']] = stats['by_lesion_type'].get(e['lesion_type'], 0) + 1

    output = {
        'subset': 'B_lesion_localization',
        'description': 'Lesion localization evaluation set',
        'num_images': len(final_entries),
        'statistics': stats,
        'entries': final_entries,
    }

    ann_path = os.path.join(OUTPUT_DIR, 'annotations.json')
    with open(ann_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f'\n✅ Subset B built: {len(final_entries)} images')
    print(f'   Images: {OUTPUT_IMAGES}/')
    print(f'   Masks:  {OUTPUT_MASKS}/')
    print(f'   Annotations: {ann_path}')
    print(f'\n   Statistics:')
    for k, v in stats.items():
        print(f'     {k}: {v}')


if __name__ == '__main__':
    main()
