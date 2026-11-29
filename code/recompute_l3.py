"""
Regenerate Subset C spatial-relation labels with coherent semantics and
recompute L3 metrics (Containment Accuracy + Directional Accuracy).

Position semantics (matches the corrected eval_oracle.compute_relations):
  - contained lesion -> 'inside'
  - not-contained  -> centroid direction (above/below/left/right), or 'centered'

The original annotations.json stored an incoherent 'relative_position' for the
20 contained LGG entries (auto-generated centroid offsets like 'above' /
'below and to the right of' for tumors that are inside the brain). This script
backups the original file and rewrites 'relative_position'/'relative_description'
using the deterministic rule, then recomputes Oracle and HierGCG metrics from
the masks (no model inference required).

Usage:
  python medhiergcg_bench/recompute_l3.py
"""
import os, json, shutil
import numpy as np
from PIL import Image


# --- spatial reasoning algorithm (mirrors eval_oracle.compute_relations) ---

def centroid(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return (xs.mean(), ys.mean())


def compute_relations(organ_mask, lesion_mask, organ_name='organ'):
    intersection = np.logical_and(lesion_mask > 0, organ_mask > 0).sum()
    lesion_area = (lesion_mask > 0).sum()
    containment = intersection / lesion_area if lesion_area > 0 else 0

    contained = bool(containment > 0.3)
    relations = {
        'contained': contained,
        'containment_ratio': round(float(containment), 3),
        'relative_position': 'inside' if contained else None,
    }

    if not contained:
        organ_c = centroid(organ_mask)
        lesion_c = centroid(lesion_mask)
        if organ_c and lesion_c:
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


def load_mask(path):
    m = np.array(Image.open(path))
    if m.ndim == 3:
        m = m[:, :, 0]
    return m


def dir_keywords(pos):
    if pos is None or pos == 'inside':
        return None
    if pos == 'centered':
        return {'centered'}
    # canonicalize both the old ("to the right of") and new ("right") phrasings
    canonical = {
        'above': 'above', 'below': 'below',
        'left': 'left', 'right': 'right',
        'to the left of': 'left', 'to the right of': 'right',
    }
    return {canonical.get(k, k) for k in pos.split(' and ')}


# --- main flow ---

GT_DIR = 'medhiergcg_bench/subset_c_hierarchical'
ORACLE_OUT = 'medhiergcg_bench/preds/enhanced_oracle/eval_results.json'
HIERGCG_DIR = 'medhiergcg_bench/preds/enhanced_hiergcg'


def regenerate_annotations():
    ann_path = os.path.join(GT_DIR, 'annotations.json')
    backup = ann_path + '.bak'
    if not os.path.exists(backup):
        shutil.copy2(ann_path, backup)
        print(f'Backed up original annotations -> {backup}')
    else:
        print(f'Backup already exists -> {backup}')

    ann = json.load(open(ann_path))
    changed = 0
    for entry in ann['entries']:
        organ_mask = load_mask(os.path.join(GT_DIR, 'organ_masks', entry['organ_mask_file']))
        lesion_mask = load_mask(os.path.join(GT_DIR, 'lesion_masks', entry['lesion_mask_file']))
        rel = compute_relations(organ_mask, lesion_mask, entry['organ_name'])
        new_pos = rel['relative_position']
        old_pos = entry['relations'].get('relative_position')
        entry['relations']['relative_position'] = new_pos
        entry['relations']['relative_description'] = human_description(new_pos, entry['organ_name'])
        if new_pos != old_pos:
            changed += 1
            print(f"  {entry['id']}: '{old_pos}' -> '{new_pos}'")
    json.dump(ann, open(ann_path, 'w'), ensure_ascii=False, indent=2)
    print(f'Regenerated {changed} relative_position labels.')


def evaluate(entries, mask_loader):
    cont_correct = 0
    dir_correct = 0
    n = 0
    n_not_contained = 0
    n_eval = 0
    results = []
    for entry in entries:
        gt_rel = entry['relations']
        gt_contained = gt_rel['contained']
        gt_pos = gt_rel['relative_position']

        organ_mask, lesion_mask = mask_loader(entry)
        if organ_mask is not None and lesion_mask is not None:
            pred = compute_relations(organ_mask, lesion_mask, entry['organ_name'])
            pred_contained = pred['contained']
            pred_pos = pred['relative_position']
            n_eval += 1
        else:
            pred_contained = None
            pred_pos = None

        cont_match = (pred_contained == gt_contained)
        if cont_match:
            cont_correct += 1

        dir_match = None
        if not gt_contained:
            n_not_contained += 1
            if pred_pos is not None and pred_contained is False:
                dir_match = (dir_keywords(pred_pos) == dir_keywords(gt_pos))
            else:
                dir_match = False
            if dir_match:
                dir_correct += 1

        n += 1
        results.append({
            'id': entry['id'],
            'source': entry['source_dataset'],
            'organ_found': organ_mask is not None,
            'lesion_found': lesion_mask is not None,
            'gt_contained': gt_contained,
            'pred_contained': pred_contained,
            'containment_correct': cont_match,
            'gt_position': gt_pos,
            'pred_position': pred_pos,
            'direction_correct': dir_match,
        })

    summary = {
        'containment_accuracy': round(cont_correct / n, 4) if n else 0,
        'direction_accuracy': round(dir_correct / n_not_contained, 4) if n_not_contained else None,
        'n': n,
        'n_evaluated': n_eval,
        'n_not_contained': n_not_contained,
    }
    return results, summary


def main():
    regenerate_annotations()
    ann = json.load(open(os.path.join(GT_DIR, 'annotations.json')))
    entries = ann['entries']

    # 1) Oracle: GT organ + GT lesion masks
    def oracle_loader(entry):
        return (load_mask(os.path.join(GT_DIR, 'organ_masks', entry['organ_mask_file'])),
                load_mask(os.path.join(GT_DIR, 'lesion_masks', entry['lesion_mask_file'])))
    oracle_results, oracle_summary = evaluate(entries, oracle_loader)
    oracle_summary['experiment'] = 'Oracle (GT masks)'
    out = {'results': oracle_results, 'summary': oracle_summary}
    json.dump(out, open(ORACLE_OUT, 'w'), ensure_ascii=False, indent=2)

    # 2) HierGCG: saved predicted masks (no model re-run)
    def hiergcg_loader(entry):
        subdir = os.path.join(HIERGCG_DIR, entry['id'])
        organ_path = os.path.join(subdir, 'organ.png')
        lesion_path = os.path.join(subdir, 'lesion.png')
        organ_mask = load_mask(organ_path) if os.path.exists(organ_path) else None
        lesion_mask = load_mask(lesion_path) if os.path.exists(lesion_path) else None
        return (organ_mask, lesion_mask)
    hier_results, hier_summary = evaluate(entries, hiergcg_loader)
    hier_summary['experiment'] = 'HierGCG (explicit prompts)'
    hier_summary['organ_found_rate'] = round(sum(1 for r in hier_results if r['organ_found']) / len(hier_results), 4)
    hier_summary['lesion_found_rate'] = round(sum(1 for r in hier_results if r['lesion_found']) / len(hier_results), 4)
    out = {'results': hier_results, 'summary': hier_summary}
    json.dump(out, open(os.path.join(HIERGCG_DIR, 'eval_results.json'), 'w'), ensure_ascii=False, indent=2)

    print('\n' + '=' * 56)
    for name, s in [('Oracle', oracle_summary), ('HierGCG', hier_summary)]:
        print(f'{name}: {json.dumps(s, indent=2)}')

    # per-config detail for HierGCG conditional (both masks found)
    cond = [r for r in hier_results if r['organ_found'] and r['lesion_found']]
    cond_cont = sum(1 for r in cond if r['containment_correct'])
    cond_n_not = sum(1 for r in cond if not r['gt_contained'])
    cond_dir = sum(1 for r in cond if (not r['gt_contained']) and r['direction_correct'])
    print(f'\nHierGCG conditional (both masks found, n={len(cond)}):')
    print(f'  containment: {cond_cont}/{len(cond)} = {cond_cont/len(cond):.4f}')
    print(f'  direction (not-contained, n={cond_n_not}): {cond_dir}/{cond_n_not}')


if __name__ == '__main__':
    main()
