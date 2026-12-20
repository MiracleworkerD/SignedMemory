'First-column Fisher direction diagnostics from frozen held-out raw scores.'
from pathlib import Path
import argparse
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ['general7b', 'math1p5b', 'gsm_general7b', 'gsm_math1p5b',
            'prefix_prm_math', 'prefix_prm_gsm']
MIN_TRAIN_CLASS = 80


def class_counts(y):
    return [int(np.sum(y == c)) for c in (0, 1)]


def direction_moments(current, historical, y):
    """Balanced ddof=1 within-current-class covariance and exact sample derivative."""
    counts = class_counts(y)
    result = {'test_pair_class_counts': counts, 'pair_weight': counts[0] * counts[1]}
    if min(counts) < 2:
        return {**result, 'status': 'insufficient_test_class_count'}
    means, covs = [], []
    for c in (0, 1):
        values = np.column_stack((current[y == c], historical[y == c]))
        means.append(values.mean(axis=0))
        covs.append(np.cov(values, rowvar=False, ddof=1))
    delta0, deltaj = means[1] - means[0]
    N = (covs[0] + covs[1]) / 2
    n00, n0j, njj = N[0, 0], N[0, 1], N[1, 1]
    stable = deltaj * n00 - delta0 * n0j
    result.update(delta0=float(delta0), delta_lag=float(deltaj), N00=float(n00),
                  N0j=float(n0j), Njj=float(njj),
                  undivided_margin=float(stable), class_means=np.asarray(means).tolist(),
                  class_covariances=np.asarray(covs).tolist())
    if n00 <= 0:
        return {**result, 'status': 'nonpositive_current_variance'}
    result['signed_snr_derivative'] = float(stable / n00 ** 1.5)
    result['current_signed_snr'] = float(delta0 / np.sqrt(n00))
    result['residual_column_ratio'] = float(n0j / n00)
    result['current_gap_positive'] = bool(delta0 > 0)
    result['gamma'] = float(deltaj / delta0 - n0j / n00) if delta0 != 0 else None
    result['gap_ratio'] = float(deltaj / delta0) if delta0 != 0 else None
    result['status'] = 'ok' if delta0 > 0 else 'nonpositive_current_gap'
    result['direction'] = ('positive_lag' if stable > 0 else
                           'negative_lag' if stable < 0 else 'zero')
    # Independent numerical differentiation of the sample signed-SNR expression.
    eps = 1e-5 / max(1., np.sqrt(njj / n00))
    def snr(b):
        return (delta0 + b * deltaj) / np.sqrt(n00 + 2*b*n0j + b*b*njj)
    numerical = (snr(eps) - snr(-eps)) / (2*eps)
    error = abs(numerical - result['signed_snr_derivative'])
    result['derivative_check_absolute_error'] = float(error)
    assert error < 1e-7 * (1 + abs(result['signed_snr_derivative']))
    return result


def summarize(cells):
    valid = [c for c in cells if c['status'] == 'ok']
    counts = {d: sum(c['direction'] == d for c in valid)
              for d in ('positive_lag', 'negative_lag', 'zero')}
    weight = sum(c['pair_weight'] for c in valid)
    return {'n_cells': len(cells), 'n_positive_gap_valid_cells': len(valid),
            'status_counts': {s: sum(c['status'] == s for c in cells)
                              for s in sorted(set(c['status'] for c in cells))},
            'direction_counts_positive_gap_cells': counts,
            'pair_weight_sum': weight,
            'pair_weighted_gamma': (sum(c['pair_weight']*c['gamma'] for c in valid)/weight
                                    if weight else None),
            'pair_weighted_signed_snr_derivative':
                (sum(c['pair_weight']*c['signed_snr_derivative'] for c in valid)/weight
                 if weight else None),
            'gamma_range': [min(c['gamma'] for c in valid), max(c['gamma'] for c in valid)]
                            if valid else None}


def run_setting(name, source):
    cells, folds = [], []
    heldout_groups = set()
    for fold in range(5):
        cache = np.load(source / f'raw_{name}_fold{fold}.npz')
        raw = cache['test_raw'].astype(np.float64)
        y, group, step = (cache[k] for k in ('test_y', 'test_group', 'test_step_idx'))
        ty, ts = cache['train_y'], cache['train_step_idx']
        assert set(np.unique(y)).issubset({0, 1}) and np.all(np.isfinite(raw))
        assert not heldout_groups.intersection(np.unique(group).tolist())
        heldout_groups.update(np.unique(group).tolist())
        lookup = {(int(g), int(s)): i for i, (g, s) in enumerate(zip(group, step))}
        assert len(lookup) == len(raw), 'Duplicate group-position pair'
        eligible = [int(t) for t in np.unique(ts)
                    if min(class_counts(ty[ts == t])) >= MIN_TRAIN_CLASS]
        foldcells = []
        for t in eligible:
            current_all = np.flatnonzero(step == t)
            for lag in range(1, min(5, t) + 1):
                pairs = [(i, lookup[(int(group[i]), t-lag)]) for i in current_all
                         if (int(group[i]), t-lag) in lookup]
                current_ids = np.array([p[0] for p in pairs], dtype=int)
                historical_ids = np.array([p[1] for p in pairs], dtype=int)
                c = {'fold': fold, 'position': t+1, 'lag': lag,
                     'train_current_class_counts': class_counts(ty[ts == t]),
                     'test_current_class_counts': class_counts(y[current_all]),
                     'unmatched_current_count': len(current_all)-len(pairs),
                     'n_paired_problems': len(np.unique(group[current_ids]))}
                c.update(direction_moments(raw[current_ids], raw[historical_ids], y[current_ids]))
                cells.append(c)
                foldcells.append(c)
        folds.append({'fold': fold, 'eligible_positions': [t+1 for t in eligible],
                      'n_test_problems': len(np.unique(group)),
                      'n_test_observations': len(y), 'summary': summarize(foldcells),
                      'by_lag': {str(l): summarize([c for c in foldcells if c['lag'] == l])
                                 for l in range(1, 6)}})
    agreements = []
    for position, lag in sorted(set((c['position'], c['lag']) for c in cells)):
        these = [c for c in cells if c['position'] == position and c['lag'] == lag]
        valid = [c for c in these if c['status'] == 'ok']
        sign_counts = {d: sum(c['direction'] == d for c in valid)
                       for d in ('positive_lag', 'negative_lag', 'zero')}
        minimum = min((min(c['test_pair_class_counts']) for c in valid), default=0)
        unanimous = (len(valid) == 5 and max(sign_counts.values()) == 5)
        agreements.append({'position': position, 'lag': lag, 'n_eligible_folds': len(these),
                           'n_positive_gap_valid_folds': len(valid), 'sign_counts': sign_counts,
                           'minimum_test_class_count_across_valid_folds': minimum,
                           'five_fold_unanimous_with_at_least_20_per_test_class':
                               bool(unanimous and minimum >= 20),
                           'fold_gammas': {str(c['fold']): c.get('gamma') for c in these},
                           'fold_current_gaps': {str(c['fold']): c.get('delta0') for c in these},
                           'summary': summarize(these)})
    return {'setting': name, 'summary': summarize(cells),
            'by_lag': {str(l): summarize([c for c in cells if c['lag'] == l])
                       for l in range(1, 6)},
            'folds': folds, 'position_lag_fold_consistency': agreements, 'cells': cells}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'results/auroc')
    parser.add_argument('--output', type=Path,
                        default=ROOT/'results/snr/fisher_directions.json')
    args = parser.parse_args()
    output = {'protocol': {
        'source': 'Frozen raw_NAME_foldK.npz outer-test raw scores; no fitting or recalibration.',
        'settings': SETTINGS, 'folds': list(range(5)),
        'position_eligibility': 'Both outer-training classes have >=80 observations at the current position.',
        'positions': 'One-based outputs. Lags j=1,...,min(5,position-1). Exact same-group position pairing.',
        'conditioning': 'Both current and historical scores are conditioned on the current binary label.',
        'moments': 'Class mean gaps are class1 minus class0. N is the equal-weight mean of two ddof=1 within-current-class covariance matrices, on identical paired observations.',
        'gamma': 'delta_lag/delta0 - N0j/N00',
        'undivided_margin': 'delta_lag*N00 - delta0*N0j',
        'interpretation': 'For a positive current gap, positive gamma estimates a positive first-order signed-SNR change from adding that lag; negative gamma estimates improvement by subtracting it. This is a sample-moment point estimate of a population criterion, not a fitted method, path-conditional model verification, or evidence of actual AUROC improvement.',
        'aggregate': 'Descriptive averages across eligible fold-position cells weighted by paired n0*n1; cells with nonpositive current gap are reported separately and excluded from positive-orientation summaries. This average is not the derivative of pooled SNR.',
        'fold_consistency': 'Report every available fold sign. The descriptive support flag requires all five folds valid and unanimous plus >=20 paired observations per test class in each fold. It is not a significance test.',
        'uncertainty': 'Point estimates only; no confidence intervals, bootstrap, multiplicity testing, or statistical-significance claims.',
        'numerical_verification': 'Every valid cell derivative checked independently by central finite differences of its sample signed-SNR expression.'},
        'settings': [run_setting(name, args.source) for name in SETTINGS]}
    all_cells = [c for setting in output['settings'] for c in setting['cells']]
    output['overall_summary'] = summarize(all_cells)
    output['descriptive_examples'] = [
        {'setting': setting['setting'], **cell}
        for setting in output['settings']
        for cell in setting['position_lag_fold_consistency']
        if cell['position'] == 2 and cell['lag'] == 1]
    output['example_rule'] = 'Report the fixed earliest history-bearing position (position 2, lag 1) for every setting, without ranking by gamma.'
    output['maximum_numerical_derivative_absolute_error'] = max(
        c.get('derivative_check_absolute_error', 0) for c in all_cells)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')
    for s in output['settings']:
        print(s['setting'], json.dumps(s['summary']))
        consistent = [x for x in s['position_lag_fold_consistency']
                      if x['five_fold_unanimous_with_at_least_20_per_test_class']]
        print('  five-fold unanimous supported cells:', len(consistent),
              'positive:', sum(x['sign_counts']['positive_lag'] == 5 for x in consistent),
              'negative:', sum(x['sign_counts']['negative_lag'] == 5 for x in consistent))
        print('  lag1..3 pair-weighted gamma:',
              [s['by_lag'][str(l)]['pair_weighted_gamma'] for l in range(1,4)])


if __name__ == '__main__':
    main()
