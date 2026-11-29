"""
Build an EXPANDED Subset C (v2) with more images, for P2-1.

Keeps the SAME organ-derivation (thresholding) and spatial-relation logic as
build_subset_c.py, but samples MORE images from LGG (brain MRI) and
COVID-19_CT (lung CT). Outputs to a SEPARATE directory so the reviewed
26-image set is preserved.

Usage:
  python medhiergcg_bench/build/build_subset_c_v2.py --per-dataset 50
"""
import json, os, random, argparse
import numpy as np
from PIL import Image

random.seed(789)

DATA_ROOT = 'data/Biomed'


def derive_organ_mask(image_array, modality):
    gray = image_array
    if gray.ndim == 3:
        gray = gray.mean(axis=2)
    gray = gray.astype(np.float32)
    from scipy import ndimage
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


def centroid(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return (xs.mean(), ys.mean())


def compute_spatial_relations(organ_mask, lesion_mask, organ_name='organ'):
    """New semantics (matches recompute_l3.compute_relations):
    contained -> 'inside'; not-contained -> centroid direction or 'centered'."""
    intersection = np.logical_and(lesion_mask > 0, organ_mask > 0).sum()
    lesion_area = (lesion_mask > 0).sum()
    containment = intersection / lesion_area if lesion_area > 0 else 0
    contained = bool(containment > 0.3)
    organ_c = centroid(organ_mask)
    lesion_c = centroid(lesion_mask)
    relations = {
        'containment_ratio': round(float(containment), 3),
        'contained': contained,
        'organ_centroid': [round(float(organ_c[0]), 1), round(float(organ_c[1]), 1)] if organ_c else None,
        'lesion_centroid': [round(float(lesion_c[0]), 1), round(float(lesion_c[1]), 1)] if lesion_c else None,
        'relative_position': 'inside' if contained else None,
    }
    if not contained and organ_c and lesion_c:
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
    relations['relative_description'] = human_description(relations['relative_position'], organ_name)
    return relations


def human_description(pos, organ_name):
    if pos == 'inside':
        return f'inside the {organ_name}'
    if pos == 'centered':
        return f'centered relative to the {organ_name}'
    phrases = []
    for p in pos.split(' and '):
        if p in ('above', 'below'):
            phrases.append(p)
        elif p == 'left':
            phrases.append('to the left of')
        elif p == 'right':
            phrases.append('to the right of')
    return ' and '.join(phrases) + f' the {organ_name}'


def generate_reference_report(organ_name, lesion_name, lesion_desc, relations):
    rel_desc = relations.get('relative_description', '')
    report = f'The image shows {organ_name}. '
    report += f'Further analysis reveals {lesion_desc}. '
    report += f'The {lesion_name} is located {rel_desc}.'
    return report


def sample_entries(per_dataset):
    entries = []
    # COVID-19_CT
    ds = os.path.join(DATA_ROOT, 'COVID-19_CT/COVID-19_CT')
    ann = json.load(open(os.path.join(ds, 'test.json')))
    anns_by_img = {}
    for a in ann['annotations']:
        anns_by_img.setdefault(a['image_id'], []).append(a)
    candidates = [img for img in ann['images'] if img['id'] in anns_by_img]
    random.shuffle(candidates)
    n_covid = 0
    for img_info in candidates:
        if n_covid >= per_dataset:
            break
        img_path = os.path.join(ds, 'test', img_info['file_name'])
        if not os.path.exists(img_path):
            continue
        img = np.array(Image.open(img_path).convert('L'))
        a = anns_by_img[img_info['id']][0]
        mask_path = os.path.join(ds, 'test_mask', a['mask_file'])
        if not os.path.exists(mask_path):
            continue
        lesion_mask = np.array(Image.open(mask_path))
        if lesion_mask.ndim == 3:
            lesion_mask = lesion_mask[:, :, 0]
        organ_mask = derive_organ_mask(img, 'CT-lung')
        if (organ_mask > 0).sum() < 1000 or (lesion_mask > 0).sum() < 100:
            continue
        relations = compute_spatial_relations(organ_mask, lesion_mask, 'lung')
        lesion_desc = a.get('sentences', [{}])[0].get('raw', 'COVID-19 infection') if a.get('sentences') else 'COVID-19 infection'
        report = generate_reference_report('lung', 'infection', lesion_desc, relations)
        entries.append({
            'source_dataset': 'COVID-19_CT', 'image_array': img,
            'organ_name': 'lung', 'organ_mask': organ_mask,
            'lesion_name': 'COVID-19 infection', 'lesion_mask': lesion_mask,
            'lesion_description': lesion_desc, 'relations': relations,
            'reference_report': report, 'modality': 'CT-lung',
        })
        n_covid += 1
    print(f'COVID-19_CT: {n_covid} images')

    # LGG
    ds = os.path.join(DATA_ROOT, 'LGG/LGG')
    ann = json.load(open(os.path.join(ds, 'test.json')))
    anns_by_img = {}
    for a in ann['annotations']:
        anns_by_img.setdefault(a['image_id'], []).append(a)
    candidates = [img for img in ann['images'] if img['id'] in anns_by_img]
    random.shuffle(candidates)
    n_lgg = 0
    for img_info in candidates:
        if n_lgg >= per_dataset:
            break
        img_path = os.path.join(ds, 'test', img_info['file_name'])
        if not os.path.exists(img_path):
            continue
        img = np.array(Image.open(img_path).convert('L'))
        img_anns = anns_by_img.get(img_info['id'], [])
        if not img_anns:
            continue
        a = img_anns[0]
        mask_path = os.path.join(ds, 'test_mask', a['mask_file'])
        if not os.path.exists(mask_path):
            continue
        lesion_mask = np.array(Image.open(mask_path))
        if lesion_mask.ndim == 3:
            lesion_mask = lesion_mask[:, :, 0]
        if (lesion_mask > 0).sum() < 100:
            continue
        organ_mask = derive_organ_mask(img, 'MRI-brain')
        if (organ_mask > 0).sum() < 1000:
            continue
        relations = compute_spatial_relations(organ_mask, lesion_mask, 'brain')
        lesion_desc = a.get('sentences', [{}])[0].get('raw', 'brain tumor') if a.get('sentences') else 'brain tumor'
        report = generate_reference_report('brain', 'tumor', lesion_desc, relations)
        entries.append({
            'source_dataset': 'LGG', 'image_array': img,
            'organ_name': 'brain', 'organ_mask': organ_mask,
            'lesion_name': 'brain tumor', 'lesion_mask': lesion_mask,
            'lesion_description': lesion_desc, 'relations': relations,
            'reference_report': report, 'modality': 'MRI-brain',
        })
        n_lgg += 1
    print(f'LGG: {n_lgg} images')
    return entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--per-dataset', type=int, default=50)
    parser.add_argument('--output', default='medhiergcg_bench/subset_c_expanded')
    args = parser.parse_args()

    out_images = os.path.join(args.output, 'images')
    out_organ = os.path.join(args.output, 'organ_masks')
    out_lesion = os.path.join(args.output, 'lesion_masks')
    for d in (out_images, out_organ, out_lesion):
        os.makedirs(d, exist_ok=True)

    entries = sample_entries(args.per_dataset)
    final = []
    for i, e in enumerate(entries):
        idx = f'{i+1:04d}'
        Image.fromarray(e['image_array']).save(os.path.join(out_images, f'{idx}.png'))
        Image.fromarray((e['organ_mask'] * 255).astype(np.uint8)).save(os.path.join(out_organ, f'{idx}_organ.png'))
        Image.fromarray((e['lesion_mask'] > 0).astype(np.uint8) * 255).save(os.path.join(out_lesion, f'{idx}_lesion.png'))
        final.append({
            'id': idx, 'image_file': f'{idx}.png',
            'organ_mask_file': f'{idx}_organ.png', 'lesion_mask_file': f'{idx}_lesion.png',
            'source_dataset': e['source_dataset'], 'modality': e['modality'],
            'organ_name': e['organ_name'], 'lesion_name': e['lesion_name'],
            'lesion_description': e['lesion_description'],
            'relations': e['relations'], 'reference_report': e['reference_report'],
        })

    stats = {'num_images': len(final), 'by_dataset': {}, 'by_modality': {},
             'containment_stats': {'contained': 0, 'not_contained': 0}}
    for e in final:
        stats['by_dataset'][e['source_dataset']] = stats['by_dataset'].get(e['source_dataset'], 0) + 1
        stats['by_modality'][e['modality']] = stats['by_modality'].get(e['modality'], 0) + 1
        if e['relations']['contained']:
            stats['containment_stats']['contained'] += 1
        else:
            stats['containment_stats']['not_contained'] += 1

    output = {
        'subset': 'C_hierarchical_gcg_expanded',
        'description': 'Expanded hierarchical GCG evaluation (P2-1)',
        'note': 'Organ masks derived via thresholding; lesion masks from dataset GT',
        'statistics': stats, 'entries': final,
    }
    with open(os.path.join(args.output, 'annotations.json'), 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f'\nBuilt {len(final)} images -> {args.output}/')
    print('stats:', json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
