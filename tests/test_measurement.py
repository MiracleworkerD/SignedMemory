'Regression tests for original-step selection and independent cluster units.'
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from measure_lambda import parse_original_prefix
from measure_epsilon import parse_record
from measurement_utils import add_episode, summarize


def record(steps):
    return {'question': {'pre_generated_steps': ['a','b','c']}, 'label': {'steps': steps}}


def step(text, rating, chosen=0):
    return {'completions': [{'text': text, 'rating': rating}], 'chosen_completion': chosen}


class MeasurementTests(unittest.TestCase):
    def test_null_choice_retains_original_negative(self):
        self.assertEqual(parse_original_prefix(record([step('a',1), step('b',-1,None)])), [0,1])

    def test_repaired_prefix_is_not_original(self):
        s=step('a',-1,1)
        s['completions'].append({'text':'repair','rating':1})
        self.assertEqual(parse_original_prefix(record([s,step('b',1)])), [1])

    def test_unknown_does_not_bridge(self):
        self.assertEqual(parse_original_prefix(record([step('a',1),step('b',None),step('c',-1)])), [0])

    def test_conflicting_duplicate_is_not_arbitrary(self):
        s=step('a',1); s['completions'].append({'text':'a','rating':-1})
        self.assertEqual(parse_original_prefix(record([s])), [])

    def test_neutral_sensitivity(self):
        r=record([step('a',1),step('b',0),step('c',-1)])
        self.assertEqual(parse_original_prefix(r,'error'),[0,1,1])
        self.assertEqual(parse_original_prefix(r,'censor'),[0])

    def test_ms_alignment_and_problem_identity(self):
        self.assertEqual(parse_record('Q Step 1: a ки\nStep 2: b ки','Q Step 1: a +\nStep 2: b -'), ('Q',[0,1]))
        with self.assertRaises(ValueError):
            parse_record('Q Step 1: a ки','Q Step 1: different +')

    def test_repeated_problem_is_one_bootstrap_cluster(self):
        c={}; add_episode(c,'Q',[0,1]); add_episode(c,'Q',[0,0])
        s=summarize(c,n_boot=20)
        self.assertEqual(s['n_problem_clusters'],1)
        self.assertEqual(s['counts']['episodes'],2)
        self.assertEqual(s['ci95']['lambda'],[.5,.5])

if __name__ == '__main__':
    unittest.main()
