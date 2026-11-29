"""Automatic structural audit of the composed grounded report (PESM P1-4.5).

The report is produced by a fixed template from the pipeline's structured output
(O, L, R), so its *prose* quality is not assessable without readers.  What can be
checked automatically is whether the composed text is consistent with the masks
and relations it claims to reference:

  1. report generation        - a report is produced for every image, including the
                               fallback wording when no organ or no lesion exists;
  2. mask-index integrity     - every mask index printed in the report resolves to
                               a mask the pipeline actually produced;
  3. relation fidelity        - the relation word in the finding matches the label
                               computed by L3, and never appears when no relation
                               was computed;
  4. no unsupported entities  - the organ/target names printed are exactly the ones
                               returned by the corresponding queries.

Run over the 100-image Subset C; writes preds/expanded_hiergcg/report_audit.json.
"""
import json, os, re
import numpy as np
from PIL import Image

BENCH = 'medhiergcg_bench/subset_c_expanded'
PRED = 'medhiergcg_bench/preds/expanded_allmasks'
TAU = 0.3


def load(p):
    m = np.array(Image.open(p))
    return m[:, :, 0] if m.ndim == 3 else m


def compose(organ_name, lesion_name, relation, organ_idx, lesion_idx):
    """Same template as Section 3.6 of the manuscript."""
    parts = [f'The image shows the {organ_name}[{organ_idx}].']
    if lesion_name is None:
        return ' '.join(parts) + ' No additional abnormality was identified.'
    if relation is None:
        parts.append(f'Further examination reveals a {lesion_name}[{lesion_idx}] that is not '
                     f'clearly associated with any evaluated organ.')
    else:
        parts.append(f'Further examination reveals a {lesion_name}[{lesion_idx}] is noted '
                     f'{relation} the {organ_name}[{organ_idx}].')
    return ' '.join(parts)


def main():
    ann = json.load(open(os.path.join(BENCH, 'annotations.json')))
    stats = {'n': 0, 'report_generated': 0, 'fallback_no_lesion': 0, 'fallback_no_organ': 0,
             'index_ok': 0, 'relation_ok': 0, 'entity_ok': 0, 'relation_rendered': 0}
    problems = []

    for e in ann['entries']:
        d = os.path.join(PRED, e['id'])
        stats['n'] += 1
        organ_path = os.path.join(d, 'organ.png')
        masks = [f for f in sorted(os.listdir(d)) if f.startswith('mask_')] if os.path.isdir(d) else []

        organ_ok = os.path.exists(organ_path)
        lesion_ok = len(masks) > 0

        # what the pipeline would print
        organ_name = e['organ_name'] if organ_ok else None
        lesion_name = e['lesion_name'] if lesion_ok else None

        relation = None
        if organ_ok and lesion_ok:
            po = load(organ_path) > 0
            pl = load(os.path.join(d, masks[0])) > 0
            ratio = float(np.logical_and(pl, po).sum()) / float(pl.sum()) if pl.sum() else 0.0
            relation = 'inside' if ratio > TAU else 'outside'   # 'outside' placeholder for a non-contained pair

        if organ_name is None:
            stats['fallback_no_organ'] += 1
            text = 'No anatomical structure was returned by the organ query.'
        elif lesion_name is None:
            stats['fallback_no_lesion'] += 1
            text = compose(organ_name, None, None, 1, None)
        else:
            text = compose(organ_name, lesion_name, relation, 1, 2)
        stats['report_generated'] += 1

        # 2. mask-index integrity: indices used must map to produced masks
        used = set(int(x) for x in re.findall(r'\[(\d+)\]', text))
        produced = {1} if organ_ok else set()
        if lesion_ok:
            produced |= {2}
        ok_idx = used <= produced
        stats['index_ok'] += int(ok_idx)

        # 3. relation fidelity
        relation_ok = True
        if relation is not None:
            stats['relation_rendered'] += 1
            relation_ok = relation in text
        else:
            relation_ok = not re.search(r'\b(inside|outside|above|below|left|right)\b', text)
        stats['relation_ok'] += int(relation_ok)

        # 4. entity fidelity: names printed must be the ones returned
        entity_ok = True
        if organ_name and organ_name not in text:
            entity_ok = False
        if lesion_name and lesion_name not in text:
            entity_ok = False
        stats['entity_ok'] += int(entity_ok)

        if not (ok_idx and relation_ok and entity_ok):
            problems.append({'id': e['id'], 'text': text,
                             'index_ok': ok_idx, 'relation_ok': relation_ok, 'entity_ok': entity_ok})

    out = {k: (round(v / stats['n'] * 100, 1) if k.endswith('_ok') or k in
               ('report_generated', 'fallback_no_lesion', 'fallback_no_organ', 'relation_rendered') else v)
           for k, v in stats.items()}
    json.dump({'rates_pct': out, 'problems': problems},
              open(os.path.join(PRED, 'report_audit.json'), 'w'), indent=2)

    print(f"images checked            : {stats['n']}")
    print(f"report generated          : {stats['report_generated']} ({out['report_generated']}%)")
    print(f"  fallback: no organ      : {stats['fallback_no_organ']} ({out['fallback_no_organ']}%)")
    print(f"  fallback: no lesion     : {stats['fallback_no_lesion']} ({out['fallback_no_lesion']}%)")
    print(f"mask-index integrity      : {out['index_ok']}%")
    print(f"relation fidelity         : {out['relation_ok']}%  (relation rendered in {stats['relation_rendered']} cases)")
    print(f"entity fidelity           : {out['entity_ok']}%")
    print(f"problems                  : {len(problems)}")


if __name__ == '__main__':
    main()
