"""
Build Subset A: Organ Segmentation Evaluation Set

Samples images from BTCV, COVID-19_CT, aorta, FH-PS-AOP test sets.
Each entry: {image, modality, organs: [{name, mask_path}]}

Output: medhiergcg_bench/subset_a_organ_seg/annotations.json
"""
import json, os, re, random, shutil
import numpy as np
from PIL import Image

random.seed(42)

DATA_ROOT = 'data/Biomed'
OUTPUT_DIR = 'medhiergcg_bench/subset_a_organ_seg'
OUTPUT_IMAGES = os.path.join(OUTPUT_DIR, 'images')
OUTPUT_MASKS = os.path.join(OUTPUT_DIR, 'masks')

# ─── Dataset configs ──────────────────────────────────────────────────
# (dataset_path, split, num_samples, modality_hint, min_organs)
DATASETS = [
    ('BTCV/BTCV',               'test', 40, 'CT-abdomen',   2),
    ('FH-PS-AOP/FH-PS-AOP',     'test', 30, 'ultrasound',   2),
    ('aorta/aorta',             'test', 20, 'CT-abdomen',   1),
    ('COVID-19_CT/COVID-19_CT', 'test', 10, 'CT-lung',      1),
]

# ─── Organ name extraction from mask filename ─────────────────────────
def extract_organ_name(mask_file):
    """Extract organ name from mask filename.

    Examples:
      'BTCV-0-90_CT_abdomen_right+kidney.png' -> 'right kidney'
      'aorta-8-47_CT_abdomen_aorta.png'       -> 'aorta'
      'coronacases_002_28_CT_lung_COVID-19+infection.png' -> 'COVID-19 infection'
    """
    base = os.path.splitext(mask_file)[0]
    # The organ name is typically after the last '_'
    # But we need to handle compound names like 'right+kidney'
    # Strategy: find the part that comes after a known prefix pattern
    # The image filename pattern is: {id}_{modality}_{organ}.png
    # The mask filename pattern is: {image_name}_{organ}.png

    # Try to match: everything after the image file_name
    # Simpler: take the last segment after splitting by '_'
    # and replace '+' with ' '
    parts = base.split('_')
    if len(parts) >= 2:
        organ_part = parts[-1]
        return organ_part.replace('+', ' ')
    return base.replace('+', ' ')


def validate_mask(mask_path, img_size):
    """Check mask is valid binary and matches image size.
    Handles grayscale and RGBA masks."""
    if not os.path.exists(mask_path):
        return False, None
    mask_img = Image.open(mask_path)
    mask = np.array(mask_img)

    # Handle RGBA (4-channel) masks: take first channel or alpha
    if mask.ndim == 3:
        if mask.shape[2] == 4:
            mask = mask[:, :, 0]  # use Red channel
        elif mask.shape[2] == 3:
            mask = mask[:, :, 0]
        else:
            mask = mask[:, :, 0]

    # Check spatial dimensions match image
    if mask.shape != (img_size[1], img_size[0]):
        return False, None

    nonzero = int((mask > 0).sum())
    if nonzero < 100:  # too small, skip
        return False, None
    return True, mask


def process_dataset(ds_path, split, num_samples, modality, min_organs=2):
    """Process one dataset, return list of entries."""
    ds_full = os.path.join(DATA_ROOT, ds_path)
    ann_path = os.path.join(ds_full, f'{split}.json')
    img_dir = os.path.join(ds_full, split)
    mask_dir = os.path.join(ds_full, f'{split}_mask')

    if not os.path.exists(ann_path):
        print(f'  SKIP {ds_path}: {ann_path} not found')
        return []

    ann = json.load(open(ann_path))
    images = ann['images']
    annotations = ann['annotations']

    # Group annotations by image_id
    anns_by_img = {}
    for a in annotations:
        anns_by_img.setdefault(a['image_id'], []).append(a)

    # Filter by minimum organs
    candidate_imgs = [img for img in images
                      if len(anns_by_img.get(img['id'], [])) >= min_organs]

    n = min(num_samples, len(candidate_imgs))
    sampled = random.sample(candidate_imgs, n) if n > 0 else []
    print(f'  {ds_path}: {len(images)} imgs, {len(candidate_imgs)} with >={min_organs} organ(s), sampled {len(sampled)}')

    entries = []
    for img_info in sampled:
        img_id = img_info['id']
        img_file = img_info['file_name']
        img_path = os.path.join(img_dir, img_file)

        if not os.path.exists(img_path):
            continue

        img = Image.open(img_path)
        img_size = img.size

        organs = []
        for a in anns_by_img.get(img_id, []):
            mask_file = a.get('mask_file', '')
            if not mask_file:
                continue
            mask_path = os.path.join(mask_dir, mask_file)

            valid, mask = validate_mask(mask_path, img_size)
            if not valid:
                continue

            organ_name = extract_organ_name(mask_file)
            organs.append({
                'name': organ_name,
                'mask_file': mask_file,
                'area_px': int((mask > 0).sum()),
            })

        if len(organs) >= min_organs:
            entries.append({
                'source_dataset': ds_path.split('/')[0],
                'image_file': img_file,
                'image_path': img_path,
                'mask_dir': mask_dir,
                'modality': modality,
                'image_size': list(img_size),
                'organs': organs,
            })

    return entries


def main():
    os.makedirs(OUTPUT_IMAGES, exist_ok=True)
    os.makedirs(OUTPUT_MASKS, exist_ok=True)

    all_entries = []
    for ds_path, split, n, modality, min_organs in DATASETS:
        print(f'\nProcessing {ds_path}...')
        entries = process_dataset(ds_path, split, n, modality, min_organs)
        all_entries.extend(entries)

    print(f'\n{"=" * 60}')
    print(f'Total sampled: {len(all_entries)} images')

    # Copy images and masks to standardized output
    print('\nCopying images and masks...')
    final_entries = []
    for i, entry in enumerate(all_entries):
        idx = f'{i+1:04d}'
        # Copy image
        src_img = entry['image_path']
        dst_img = f'{idx}.png'
        shutil.copy2(src_img, os.path.join(OUTPUT_IMAGES, dst_img))

        # Copy organ masks
        organ_list = []
        for j, organ in enumerate(entry['organs']):
            src_mask = os.path.join(entry['mask_dir'], organ['mask_file'])
            dst_mask = f'{idx}_organ{j+1}_{organ["name"].replace(" ", "_")}.png'
            if os.path.exists(src_mask):
                shutil.copy2(src_mask, os.path.join(OUTPUT_MASKS, dst_mask))
                organ_list.append({
                    'name': organ['name'],
                    'mask_file': dst_mask,
                    'area_px': organ['area_px'],
                })

        if len(organ_list) >= 1:
            final_entries.append({
                'id': idx,
                'image_file': dst_img,
                'source_dataset': entry['source_dataset'],
                'modality': entry['modality'],
                'image_size': entry['image_size'],
                'organs': organ_list,
            })

    # Save annotations
    ann_path = os.path.join(OUTPUT_DIR, 'annotations.json')
    output = {
        'subset': 'A_organ_segmentation',
        'description': 'Multi-organ segmentation evaluation set',
        'num_images': len(final_entries),
        'statistics': {
            'by_dataset': {},
            'by_modality': {},
            'total_organs': sum(len(e['organs']) for e in final_entries),
            'avg_organs_per_image': round(
                sum(len(e['organs']) for e in final_entries) / max(len(final_entries), 1), 1),
        },
        'entries': final_entries,
    }

    for e in final_entries:
        output['statistics']['by_dataset'][e['source_dataset']] = \
            output['statistics']['by_dataset'].get(e['source_dataset'], 0) + 1
        output['statistics']['by_modality'][e['modality']] = \
            output['statistics']['by_modality'].get(e['modality'], 0) + 1

    with open(ann_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f'\n✅ Subset A built: {len(final_entries)} images')
    print(f'   Images: {OUTPUT_IMAGES}/')
    print(f'   Masks:  {OUTPUT_MASKS}/')
    print(f'   Annotations: {ann_path}')
    print(f'\n   Statistics:')
    for k, v in output['statistics'].items():
        print(f'     {k}: {v}')


if __name__ == '__main__':
    main()
