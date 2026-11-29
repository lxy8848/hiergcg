"""
P0-3 (CMIG roadmap): statistical confidence intervals + significance.

Offline computation of:
  1. 95% bootstrap CIs (image-level resampling) and exact binomial (Wilson) CIs
     for the core 100-image hierarchical results (HierGCG + Flat GCG baselines).
  2. Paired significance for L1: one-shot vs per-organ decomposition Dice.

All numbers are read from the already-saved evaluation JSONs — no inference.

Usage:
  python medhiergcg_bench/compute_statistics.py
"""
import os, json
import numpy as np

BENCH = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(0)
B = 20000


def bootstrap_ci(values, metric, B=B, alpha=0.05, seed=0):
    """Image-level bootstrap CI of `metric(values)` over resampled indices."""
    values = np.asarray(values)
    n = len(values)
    rng = np.random.default_rng(seed)
    stats = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        stats[b] = metric(values[idx])
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def wilson_ci(k, n, z=1.96):
    """Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(center - half), float(center + half)


def pct(x):
    return f'{100 * x:.1f}%'


def report_prop(name, k, n, boot_values):
    lo_b, hi_b = bootstrap_ci(boot_values, lambda v: v.mean())
    lo_w, hi_w = wilson_ci(k, n)
    print(f'{name:34s} {k}/{n} = {100*k/n:.1f}%   '
          f'bootstrap 95% CI [{pct(lo_b)}, {pct(hi_b)}]   '
          f'Wilson [{pct(lo_w)}, {pct(hi_w)}]')


def main():
    out = {}

    # ---------------- HierGCG 100-image ----------------
    d = json.load(open(os.path.join(BENCH, 'preds', 'expanded_hiergcg', 'eval_results.json')))
    res = d['results']
    n = len(res)
    organ = np.array([r['organ_found'] for r in res], dtype=float)
    lesion = np.array([r['lesion_found'] for r in res], dtype=float)
    e2e = np.array([r['organ_found'] and r['lesion_found'] and r['containment_correct']
                    for r in res], dtype=float)
    both_idx = [i for i, r in enumerate(res) if r['organ_found'] and r['lesion_found']]
    cond = np.array([res[i]['containment_correct'] for i in both_idx], dtype=float)

    print('=== HierGCG 100-image (n=%d) ===' % n)
    report_prop('organ detection', int(organ.sum()), n, organ)
    report_prop('lesion mask-generation', int(lesion.sum()), n, lesion)
    report_prop('end-to-end success', int(e2e.sum()), n, e2e)
    report_prop('conditional containment (30/54)', int(cond.sum()), len(cond), cond)

    out['hiergcg'] = {
        'organ_detection': {'k': int(organ.sum()), 'n': n},
        'lesion_mask_generation': {'k': int(lesion.sum()), 'n': n},
        'e2e_success': {'k': int(e2e.sum()), 'n': n},
        'conditional_containment': {'k': int(cond.sum()), 'n': len(cond)},
    }

    # ---------------- Flat GCG baselines ----------------
    d2 = json.load(open(os.path.join(BENCH, 'preds', 'baseline_flatgcg_100', 'eval_results.json')))
    print('\n=== Flat GCG + L3 100-image ===')
    for key in ['oracle_assisted', 'deployment_realistic']:
        res2 = d2[key]['results']
        n2 = len(res2)
        organ2 = np.array([r['organ_found'] for r in res2], dtype=float)
        lesion2 = np.array([r['lesion_found'] for r in res2], dtype=float)
        e2e2 = np.array([r['organ_found'] and r['lesion_found'] and r['containment_correct']
                         for r in res2], dtype=float)
        both2 = [i for i, r in enumerate(res2) if r['organ_found'] and r['lesion_found']]
        cond2 = np.array([res2[i]['containment_correct'] for i in both2], dtype=float)
        print(f'  -- {key} (n={n2}) --')
        report_prop('  organ detection', int(organ2.sum()), n2, organ2)
        report_prop('  lesion detection', int(lesion2.sum()), n2, lesion2)
        report_prop('  end-to-end success', int(e2e2.sum()), n2, e2e2)
        report_prop('  conditional containment', int(cond2.sum()), len(cond2), cond2)

    # ---------------- L1 one-shot vs per-organ (paired) ----------------
    print('\n=== L1: one-shot vs per-organ Dice (paired per organ instance) ===')
    da = json.load(open(os.path.join(BENCH, 'preds', 'subset_a', 'eval_results.json')))
    do = json.load(open(os.path.join(BENCH, 'preds', 'baseline_oneshot_l1', 'eval_results.json')))

    per_organ = {}
    for img in da['results']:
        for org in img['organs']:
            per_organ[(img['id'], org['organ'])] = org['dice']

    one_shot = {}
    for r in do['results']:
        one_shot[(r['id'], r['name'])] = r['dice']

    # match on common (id, organ-name) keys
    common = sorted(set(per_organ) & set(one_shot))
    a = np.array([per_organ[k] for k in common], dtype=float)
    b = np.array([one_shot[k] for k in common], dtype=float)
    diffs = a - b
    print(f'  matched organ instances: {len(common)}')
    print(f'  per-organ Dice mean = {a.mean():.4f}, one-shot Dice mean = {b.mean():.4f}')
    print(f'  mean paired difference (per-organ - one-shot) = {diffs.mean():.4f}')

    # paired bootstrap CI of the mean difference
    lo, hi = bootstrap_ci(diffs, lambda v: v.mean())
    print(f'  paired bootstrap 95% CI of mean diff: [{lo:.4f}, {hi:.4f}]')

    # Wilcoxon signed-rank test
    try:
        from scipy.stats import wilcoxon
        w, p = wilcoxon(a, b)
        print(f'  Wilcoxon signed-rank: W={w:.1f}, p={p:.3e}')
    except ImportError:
        print('  scipy not available; skipping Wilcoxon')

    # also report whether one-shot > per-organ for ANY instance (sanity)
    print(f'  instances where per-organ >= one-shot: {(a >= b).sum()}/{len(common)}')

    out['l1_paired'] = {
        'matched_instances': len(common),
        'per_organ_mean': float(a.mean()),
        'one_shot_mean': float(b.mean()),
        'mean_diff': float(diffs.mean()),
        'diff_bootstrap_ci': [lo, hi],
    }

    out_path = os.path.join(BENCH, 'preds', 'statistics_results.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f'\nSaved to {out_path}')


if __name__ == '__main__':
    main()
