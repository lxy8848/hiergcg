"""
Build Subset C: Hierarchical GCG Evaluation Set

For each image, we need:
  - Organ mask(s) (anatomical context)
  - Lesion mask (pathological finding)
  - Spatial relationship (contain/above/below/left/right)
  - Reference grounded report

Strategy (since no single local dataset has both organ+lesion):
  1. For COVID-19_CT: derive lung field via thresholding (organ) + infection mask (lesion)
  2. For LGG: derive brain region via thresholding (organ) + tumor mask (lesion)
  3. Compute spatial relationships from mask geometry
  4. Generate template-based reference reports

Output: medhiergcg_bench/subset_c_hierarchical/annotations.json
"""
import json, os, re, random, shutil
import numpy as np
from PIL import Image

random.seed(456)

DATA_ROOT = 'data/Biomed'
OUTPUT_DIR = 'medhiergcg_bench/subset_c_hierarchical'
OUTPUT_IMAGES = os.path.join(OUTPUT_DIR, 'images')
OUTPUT_ORGAN_MASKS = os.path.join(OUTPUT_DIR, 'organ_masks')
OUTPUT_LESION_MASKS = os.path.join(OUTPUT_DIR, 'lesion_masks')

# Exclude images already in A and B
EXCLUDE_FILES = set()
for ann_path in ['medhiergcg_bench/subset_a_organ_seg/annotations.json',
                  'medhiergcg_bench/subset_b_lesion/annotations.json']:
    if os.path.exists(ann_path):
        data = json.load(open(ann_path))
        for e in data.get('entries', []):
            EXCLUDE_FILES.add(e.get('image_file', ''))


def derive_organ_mask(image_array, modality):
    """Derive a rough organ region mask via thresholding.

    For CT-lung: lung field is dark (air), threshold low HU values
    For MRI-brain: brain is bright, threshold high values
    """
    gray = image_array
    if gray.ndim == 3:
        gray = gray.mean(axis=2)
    gray = gray.astype(np.float32)

    if modality == 'CT-lung':
        # Lung regions are darker than surrounding tissue
        # Use Otsu-like threshold on the darker side
        threshold = np.percentile(gray[gray < np.percentile(gray, 80)], 50)
        organ_mask = (gray < threshold) & (gray > 10)  # exclude pure black background
    elif modality == 'MRI-brain':
        # Brain is brighter than background
        threshold = np.percentile(gray, 30)
        organ_mask = gray > threshold
    else:
        # Generic: take brighter 60% as foreground
        threshold = np.percentile(gray, 40)
        organ_mask = gray > threshold

    # Clean up: remove small regions
    from scipy import ndimage
    organ_mask = ndimage.binary_fill_holes(organ_mask)
    # Remove small objects
    labeled, num = ndimage.label(organ_mask)
    if num > 1:
        sizes = ndimage.sum(organ_mask, labeled, range(1, num + 1))
        # Keep largest 2 regions (e.g., left and right lung)
        top_ids = np.argsort(sizes)[-2:] + 1
        organ_mask = np.isin(labeled, top_ids)

    return organ_mask.astype(np.uint8)


def compute_spatial_relations(organ_mask, lesion_mask, organ_name='organ'):
    """Compute spatial relationship between lesion and organ."""
    # Containment: how much of lesion is inside organ
    intersection = np.logical_and(lesion_mask > 0, organ_mask > 0).sum()
    lesion_area = (lesion_mask > 0).sum()
    containment = intersection / lesion_area if lesion_area > 0 else 0

    # Centroids
    def centroid(mask):
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return None
        return (xs.mean(), ys.mean())

    organ_c = centroid(organ_mask)
    lesion_c = centroid(lesion_mask)

    relations = {
        'containment_ratio': round(float(containment), 3),
        'contained': bool(containment > 0.3),
        'organ_centroid': [round(float(organ_c[0]), 1), round(float(organ_c[1]), 1)] if organ_c else None,
        'lesion_centroid': [round(float(lesion_c[0]), 1), round(float(lesion_c[1]), 1)] if lesion_c else None,
    }

    if organ_c and lesion_c:
        dx = lesion_c[0] - organ_c[0]
        dy = lesion_c[1] - organ_c[1]
        h, w = organ_mask.shape[1], organ_mask.shape[0]
        dx_norm = dx / w
        dy_norm = dy / h

        rel_parts = []
        if dy_norm < -0.05: rel_parts.append('above')
        elif dy_norm > 0.05: rel_parts.append('below')
        if dx_norm < -0.05: rel_parts.append('to the left of')
        elif dx_norm > 0.05: rel_parts.append('to the right of')

        relations['relative_position'] = ' and '.join(rel_parts) if rel_parts else 'centered'
        if containment > 0.3:
            relations['relative_description'] = f'inside the {organ_name}'
        elif rel_parts:
            relations['relative_description'] = f'{" and ".join(rel_parts)} the {organ_name}'
        else:
            relations['relative_description'] = f'centered in the {organ_name}'

    return relations


def generate_reference_report(organ_name, lesion_name, lesion_desc, relations):
    """Generate a template-based grounded reference report."""
    containment = relations.get('containment_ratio', 0)
    rel_desc = relations.get('relative_description', '')

    report = f'The image shows {organ_name}. '
    report += f'Further analysis reveals {lesion_desc}. '
    if containment > 0.3:
        report += f'The {lesion_name} is located {rel_desc}.'
    else:
        report += f'The {lesion_name} is {rel_desc}.'

    return report


def process_images():
    """Build Subset C from COVID-19_CT and LGG."""
    entries = []

    # ── COVID-19_CT: lung (organ) + infection (lesion) ──
    print('Processing COVID-19_CT...')
    ds = os.path.join(DATA_ROOT, 'COVID-19_CT/COVID-19_CT')
    test_json = os.path.join(ds, 'test.json')
    if os.path.exists(test_json):
        ann = json.load(open(test_json))
        anns_by_img = {}
        for a in ann['annotations']:
            anns_by_img.setdefault(a['image_id'], []).append(a)

        candidates = [img for img in ann['images']
                      if img['id'] in anns_by_img
                      and img['file_name'] not in EXCLUDE_FILES]
        sampled = random.sample(candidates, min(20, len(candidates)))
        print(f'  COVID-19_CT: sampled {len(sampled)} images')

        for img_info in sampled:
            img_file = img_info['file_name']
            img_path = os.path.join(ds, 'test', img_file)
            if not os.path.exists(img_path):
                continue

            img = np.array(Image.open(img_path).convert('L'))
            a = anns_by_img[img_info['id']][0]
            mask_path = os.path.join(ds, 'test_mask', a['mask_file'])
            if not os.path.exists(mask_path):
                continue

            lesion_mask = np.array(Image.open(mask_path))
            if lesion_mask.ndim == 3: lesion_mask = lesion_mask[:, :, 0]

            # Derive lung field as organ
            organ_mask = derive_organ_mask(img, 'CT-lung')
            if (organ_mask > 0).sum() < 1000:
                continue

            relations = compute_spatial_relations(organ_mask, lesion_mask, 'lung')
            lesion_desc = a.get('sentences', [{}])[0].get('raw', 'COVID-19 infection') if a.get('sentences') else 'COVID-19 infection'
            report = generate_reference_report('lung', 'infection', lesion_desc, relations)

            entries.append({
                'source_dataset': 'COVID-19_CT',
                'image_path': img_path,
                'image_array': img,
                'organ_name': 'lung',
                'organ_mask': organ_mask,
                'lesion_name': 'COVID-19 infection',
                'lesion_mask': lesion_mask,
                'lesion_description': lesion_desc,
                'relations': relations,
                'reference_report': report,
                'modality': 'CT-lung',
            })

    # ── LGG: brain (organ) + tumor (lesion) ──
    print('Processing LGG...')
    ds = os.path.join(DATA_ROOT, 'LGG/LGG')
    test_json = os.path.join(ds, 'test.json')
    if os.path.exists(test_json):
        ann = json.load(open(test_json))
        anns_by_img = {}
        for a in ann['annotations']:
            anns_by_img.setdefault(a['image_id'], []).append(a)

        candidates = [img for img in ann['images']
                      if img['id'] in anns_by_img
                      and img['file_name'] not in EXCLUDE_FILES]
        sampled = random.sample(candidates, min(20, len(candidates)))
        print(f'  LGG: sampled {len(sampled)} images')

        for img_info in sampled:
            img_file = img_info['file_name']
            img_path = os.path.join(ds, 'test', img_file)
            if not os.path.exists(img_path):
                continue

            img = np.array(Image.open(img_path).convert('L'))
            img_anns = anns_by_img.get(img_info['id'], [])
            if not img_anns:
                continue

            a = img_anns[0]  # tumor annotation
            mask_path = os.path.join(ds, 'test_mask', a['mask_file'])
            if not os.path.exists(mask_path):
                continue

            lesion_mask = np.array(Image.open(mask_path))
            if lesion_mask.ndim == 3: lesion_mask = lesion_mask[:, :, 0]
            if (lesion_mask > 0).sum() < 100:
                continue

            # Derive brain region as organ
            organ_mask = derive_organ_mask(img, 'MRI-brain')
            if (organ_mask > 0).sum() < 1000:
                continue

            relations = compute_spatial_relations(organ_mask, lesion_mask, 'brain')
            lesion_desc = a.get('sentences', [{}])[0].get('raw', 'brain tumor') if a.get('sentences') else 'brain tumor'
            report = generate_reference_report('brain', 'tumor', lesion_desc, relations)

            entries.append({
                'source_dataset': 'LGG',
                'image_path': img_path,
                'image_array': img,
                'organ_name': 'brain',
                'organ_mask': organ_mask,
                'lesion_name': 'brain tumor',
                'lesion_mask': lesion_mask,
                'lesion_description': lesion_desc,
                'relations': relations,
                'reference_report': report,
                'modality': 'MRI-brain',
            })

    return entries


def main():
    os.makedirs(OUTPUT_IMAGES, exist_ok=True)
    os.makedirs(OUTPUT_ORGAN_MASKS, exist_ok=True)
    os.makedirs(OUTPUT_LESION_MASKS, exist_ok=True)

    print(f'Excluded {len(EXCLUDE_FILES)} images from A+B\n')
    entries = process_images()

    print(f'\n{"=" * 60}')
    print(f'Total: {len(entries)} images with organ+lesion+relations')

    # Save
    final_entries = []
    for i, entry in enumerate(entries):
        idx = f'{i+1:04d}'

        # Save image
        img_pil = Image.fromarray(entry['image_array'])
        img_pil.save(os.path.join(OUTPUT_IMAGES, f'{idx}.png'))

        # Save organ mask
        Image.fromarray((entry['organ_mask'] * 255).astype(np.uint8)).save(
            os.path.join(OUTPUT_ORGAN_MASKS, f'{idx}_organ.png'))

        # Save lesion mask
        Image.fromarray((entry['lesion_mask'] > 0).astype(np.uint8) * 255).save(
            os.path.join(OUTPUT_LESION_MASKS, f'{idx}_lesion.png'))

        final_entries.append({
            'id': idx,
            'image_file': f'{idx}.png',
            'organ_mask_file': f'{idx}_organ.png',
            'lesion_mask_file': f'{idx}_lesion.png',
            'source_dataset': entry['source_dataset'],
            'modality': entry['modality'],
            'organ_name': entry['organ_name'],
            'lesion_name': entry['lesion_name'],
            'lesion_description': entry['lesion_description'],
            'relations': entry['relations'],
            'reference_report': entry['reference_report'],
        })

    # Statistics
    stats = {
        'num_images': len(final_entries),
        'by_dataset': {},
        'by_modality': {},
        'containment_stats': {'high (>0.5)': 0, 'medium (0.2-0.5)': 0, 'low (<0.2)': 0},
    }
    for e in final_entries:
        stats['by_dataset'][e['source_dataset']] = stats['by_dataset'].get(e['source_dataset'], 0) + 1
        stats['by_modality'][e['modality']] = stats['by_modality'].get(e['modality'], 0) + 1
        cont = e['relations']['containment_ratio']
        if cont > 0.5: stats['containment_stats']['high (>0.5)'] += 1
        elif cont > 0.2: stats['containment_stats']['medium (0.2-0.5)'] += 1
        else: stats['containment_stats']['low (<0.2)'] += 1

    output = {
        'subset': 'C_hierarchical_gcg',
        'description': 'Hierarchical GCG evaluation: organ+lesion+spatial relations',
        'note': 'Organ masks derived via thresholding; lesion masks from dataset GT',
        'statistics': stats,
        'entries': final_entries,
    }

    ann_path = os.path.join(OUTPUT_DIR, 'annotations.json')
    with open(ann_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f'\n✅ Subset C built: {len(final_entries)} images')
    print(f'   Images: {OUTPUT_IMAGES}/')
    print(f'   Organ masks: {OUTPUT_ORGAN_MASKS}/')
    print(f'   Lesion masks: {OUTPUT_LESION_MASKS}/')
    print(f'   Annotations: {ann_path}')
    print(f'\n   Statistics:')
    for k, v in stats.items():
        print(f'     {k}: {v}')

    # Print sample reports
    print(f'\n{"=" * 60}')
    print('Sample reference reports:')
    for e in final_entries[:3]:
        print(f'\n  [{e["id"]}] {e["source_dataset"]}')
        print(f'  Report: {e["reference_report"]}')
        print(f'  Relations: containment={e["relations"]["containment_ratio"]}, '
              f'relative={e["relations"].get("relative_position", "?")}')


if __name__ == '__main__':
    main()
