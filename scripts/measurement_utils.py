'Count observed labels and bootstrap independent problem clusters on CPU.'
from collections import defaultdict
import numpy as np

COLUMNS = ['n00', 'n01', 'n10', 'n11', 'initial0', 'initial1', 'steps0', 'steps1', 'episodes']


def episode_counts(ep):
    a = np.zeros(9, dtype=np.int64)
    if not ep:
        return a
    a[4 + ep[0]] = 1
    a[8] = 1
    for z in ep:
        a[6 + z] += 1
    for z, y in zip(ep, ep[1:]):
        a[2 * z + y] += 1
    return a


def add_episode(clusters, key, episode):
    if episode:
        if key not in clusters:
            clusters[key] = np.zeros(9, dtype=np.int64)
        clusters[key] += episode_counts(episode)


def ratios(t):
    def div(a, b):
        return float(a / b) if b else None
    return {'lambda': div(t[1], t[0] + t[1]),
            'epsilon': div(t[2], t[2] + t[3]),
            'initial_error_probability': div(t[5], t[4] + t[5]),
            'pooled_error_probability': div(t[7], t[6] + t[7])}


def summarize(clusters, n_boot=2000, seed=20260912, recovery_identifiable=True):
    """Percentile pairs cluster bootstrap; at most one resample in memory.

    Point estimates weight observed transitions, not problems equally. Entire
    problems (including repeated solutions/annotations) are resampled together.
    """
    m = np.array(list(clusters.values()), dtype=np.int64).reshape(-1, 9)
    total = m.sum(axis=0)
    result = {'n_problem_clusters': len(m), 'counts': dict(zip(COLUMNS, map(int, total))),
              'estimates': ratios(total)}
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    for _ in range(n_boot):
        if not len(m):
            break
        sampled = m[rng.integers(len(m), size=len(m))].sum(axis=0)
        for key, value in ratios(sampled).items():
            if value is not None:
                draws[key].append(value)
    result['ci95'] = {k: np.quantile(v, [.025, .975]).tolist() for k, v in draws.items()}
    result['bootstrap'] = {'unit': 'exact problem text', 'replicates': n_boot, 'seed': seed,
                           'interval': 'percentile', 'valid_replicates': {k: len(v) for k,v in draws.items()}}
    if not recovery_identifiable:
        result['observed_epsilon_ratio_not_population_estimate'] = result['estimates']['epsilon']
        result['estimates']['epsilon'] = None
        result['ci95'].pop('epsilon', None)
    return result


def main():
    """Compute the combined dataset transition measurements."""
    import argparse
    import json
    from pathlib import Path
    from measure_lambda import measure as measure_prm
    from measure_epsilon import measure as measure_ms
    p = argparse.ArgumentParser()
    p.add_argument('--n-boot', type=int, default=2000)
    p.add_argument('--output', default='results/measurements.json')
    args = p.parse_args()
    result = {'schema_version': 1, 'prm800k': measure_prm(n_boot=args.n_boot),
              'math_shepherd': measure_ms(n_boot=args.n_boot)}
    Path(args.output).write_text(json.dumps(result, indent=2) + '\n')
    print('Wrote', args.output)

if __name__ == '__main__':
    main()
