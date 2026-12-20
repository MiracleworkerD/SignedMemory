'Estimate descriptive Math-Shepherd label transitions with problem clustering.'
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import pandas as pd
from measurement_utils import add_episode, summarize, episode_counts

DATA_PATH = 'data/math_shepherd/shard0.parquet'
STEP_TAG_RE = re.compile(r'[+\-](?=\n|$)')
STEP_START_RE = re.compile(r'(?:^|\s)Step (\d+):')


def parse_episode(label_text):
    return [int(t == '-') for t in STEP_TAG_RE.findall(label_text)]


def parse_record(input_text, label_text):
    """Validate the step-marker-to-label correspondence before extracting states."""
    if STEP_TAG_RE.sub('ки', label_text) != input_text:
        raise ValueError('marker_label_text_mismatch')
    starts = list(STEP_START_RE.finditer(input_text))
    ep = parse_episode(label_text)
    if not starts or [int(s.group(1)) for s in starts] != list(range(1, len(ep) + 1)):
        raise ValueError('step_number_label_count_mismatch')
    if input_text.count('ки') != len(ep):
        raise ValueError('extra_marker')
    problem = input_text[:starts[0].start()].strip()
    if not problem:
        raise ValueError('empty_problem')
    return problem, ep


def measure(path=DATA_PATH, n_boot=2000):
    df = pd.read_parquet(path)
    clusters = {'all': {}}
    audits = {'all': Counter()}
    positions = {}
    for row in df.itertuples(index=False):
        task = str(row.task)
        clusters.setdefault(task, {})
        audits.setdefault(task, Counter())
        for scope in ('all', task):
            audits[scope]['input_rows'] += 1
        try:
            problem, ep = parse_record(row.input, row.label)
        except ValueError as exc:
            for scope in ('all', task):
                audits[scope]['excluded_' + str(exc)] += 1
            continue
        for scope in ('all', task):
            audits[scope]['included_rows'] += 1
            audits[scope]['multi_step_rows'] += len(ep) >= 2
            audits[scope]['rows_with_label_recovery'] += any(x == 1 and y == 0 for x,y in zip(ep, ep[1:]))
            add_episode(clusters[scope], (task, problem), ep)
            pp = positions.setdefault(scope, {})
            for i,z in enumerate(ep):
                pp.setdefault(i + 1, [0,0])[z] += 1
    return {'source_file': str(path), 'audit': {k: dict(v) for k,v in audits.items()},
            'summaries': {k: summarize(v, n_boot) for k,v in clusters.items()},
            'by_position_counts_0_1': positions,
            'interpretation': 'Adjacent transitions of automatic rollout-success proxy labels in local shard 0. These are not latent logical error/recovery probabilities. Exact problem text clusters all repeated solutions within each task. Pooled estimates mix MATH and GSM8K, heterogeneous positions and problem lengths; position counts condition on observed survival.'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--path', default=DATA_PATH)
    p.add_argument('--n-boot', type=int, default=2000)
    p.add_argument('--output', default='results/measurements_mathshepherd.json')
    args = p.parse_args()
    result = measure(args.path, args.n_boot)
    Path(args.output).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'by_position_counts_0_1'}, indent=2))

if __name__ == '__main__':
    main()
