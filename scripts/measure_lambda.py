'Reconstruct PRM800K original generated prefixes by exact text matching.'
import argparse
from collections import Counter
import json
from pathlib import Path
from measurement_utils import add_episode, summarize

DATA_PATH = 'data/prm800k/phase2_train.jsonl'


def parse_original_prefix(obj, neutral='clean', audit=None):
    audit = audit if audit is not None else Counter()
    original = obj['question'].get('pre_generated_steps') or []
    episode = []
    for i, step in enumerate(obj['label']['steps']):
        if i >= len(original):
            audit['stop_beyond_original_steps'] += 1
            break
        matches = [c for c in step.get('completions', []) if c.get('text') == original[i]]
        if not matches:
            audit['stop_no_exact_match'] += 1
            break
        ratings = {c.get('rating') for c in matches}
        if len(ratings) != 1:
            audit['stop_conflicting_duplicate_ratings'] += 1
            break
        rating = ratings.pop()
        if rating not in (-1, 0, 1):
            audit['stop_unrated_or_invalid'] += 1
            break
        if rating == 0 and neutral == 'censor':
            audit['stop_neutral'] += 1
            break
        audit['rating_' + str(rating)] += 1
        if step.get('chosen_completion') is None and rating == -1:
            audit['null_choice_original_negative_retained'] += 1
        episode.append(int(rating == -1 or (rating == 0 and neutral == 'error')))
        # A different chosen prefix changes the interpretation of all later ratings.
        chosen = step.get('chosen_completion')
        if step.get('human_completion') is not None:
            audit['stop_human_continuation_after_current'] += 1
            break
        if chosen is not None and (not isinstance(chosen, int) or chosen < 0 or chosen >= len(step['completions']) or step['completions'][chosen].get('text') != original[i]):
            audit['stop_divergent_chosen_prefix_after_current'] += 1
            break
    return episode


def load_episode_ratings(path):
    with open(path) as f:
        for line in f:
            obj = json.loads(line)
            if obj.get('is_quality_control_question') or obj.get('is_initial_screening_question'):
                continue
            ep = parse_original_prefix(obj)
            if ep:
                yield ep


def measure(path=DATA_PATH, n_boot=2000):
    clusters = {k: {} for k in ('clean', 'error', 'censor')}
    audit = Counter()
    finish = Counter()
    for line in open(path):
        obj = json.loads(line)
        audit['input_rows'] += 1
        if obj.get('is_quality_control_question') or obj.get('is_initial_screening_question'):
            audit['excluded_qc_or_screening_rows'] += 1
            continue
        audit['included_rows'] += 1
        finish[obj['label'].get('finish_reason')] += 1
        key = obj['question']['problem']
        for neutral in clusters:
            ep = parse_original_prefix(obj, neutral, audit if neutral == 'clean' else None)
            if neutral == 'clean' and not ep:
                audit['empty_observed_prefix'] += 1
            add_episode(clusters[neutral], key, ep)
    return {'source_file': str(path), 'audit': dict(audit), 'finish_reasons': dict(finish),
            'primary_neutral_clean': summarize(clusters['clean'], n_boot, recovery_identifiable=False),
            'sensitivity_neutral_error': summarize(clusters['error'], n_boot, recovery_identifiable=False),
            'sensitivity_censor_at_neutral': summarize(clusters['censor'], n_boot, recovery_identifiable=False),
            'interpretation': 'Observed adjacent-label hazard in selected, annotated original-model prefixes; not an unconditional model error rate. Recovery is structurally censored. Cluster intervals quantify sampling variation, not selection or annotation bias.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--path', default=DATA_PATH)
    parser.add_argument('--n-boot', type=int, default=2000)
    parser.add_argument('--output', default='results/measurements_prm800k.json')
    args = parser.parse_args()
    result = measure(args.path, args.n_boot)
    Path(args.output).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
