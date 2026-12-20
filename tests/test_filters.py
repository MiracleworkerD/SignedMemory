'Independent projection, path-enumeration, and pairwise-ranking checks.'
import itertools
from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_probes import (  # noqa: E402
    attribution_filters, auc_precompute, ewma, finite_filters, paths, weighted_auc,
)
from simulate_memory_law import exact_moments  # noqa: E402


def state_moments(length, lam, eps, initial):
    """Joint moments obtained by enumerating states, without a Riccati recursion."""
    transition = np.array([[1-lam, lam], [eps, 1-eps]])
    states = np.array(list(itertools.product((0, 1), repeat=length)))
    weights = np.where(states[:, 0], initial, 1-initial)
    for t in range(1, length):
        weights *= transition[states[:, t-1], states[:, t]]
    mean = weights @ states
    covariance = states.T @ (weights[:, None] * states) - np.outer(mean, mean)
    return states, weights, mean, covariance


def enumerated_posterior(observations, lam, eps, initial, m0, m1, variance):
    states, weights, _, _ = state_moments(len(observations), lam, eps, initial)
    means = m0 + (m1-m0) * states
    likelihood = np.exp(-np.sum((observations-means)**2, axis=1)/(2*variance))
    weights = weights * likelihood
    return weights @ states[:, -1] / weights.sum()


def replicated_pair_auc(labels, scores, groups, multiplicity):
    indices = np.repeat(np.arange(len(labels)), multiplicity[groups])
    y, s = labels[indices], scores[indices]
    positive, negative = s[y == 1], s[y == 0]
    if not len(positive) or not len(negative):
        return np.nan
    difference = positive[:, None] - negative[None, :]
    return np.mean((difference > 0) + .5*(difference == 0))


class FiniteFilterTests(unittest.TestCase):
    def test_finite_lmmse_against_enumerated_dense_projection(self):
        observations = np.array([-.7, 1.8, .3, -.2, 2.4, .9])
        for initial in (0., .03, .47, .96, 1.):
            for m0, m1 in ((-.4, 1.3), (1.2, -.6)):
                with self.subTest(initial=initial, means=(m0, m1)):
                    lam, eps, variance = .17, .29, .8
                    linear, _, prior = finite_filters(
                        observations, [np.arange(6)], lam, eps, initial, m0, m1, variance)
                    _, _, mean, covariance = state_moments(6, lam, eps, initial)
                    assert_allclose(prior, mean, atol=2e-15)
                    for t in range(6):
                        delta = m1-m0
                        observed_covariance = delta**2*covariance[:t+1, :t+1] + variance*np.eye(t+1)
                        cross_covariance = delta*covariance[t, :t+1]
                        residual = observations[:t+1] - (m0+delta*mean[:t+1])
                        expected = mean[t] + cross_covariance @ np.linalg.solve(observed_covariance, residual)
                        self.assertAlmostEqual(linear[t], expected, places=12)

    def test_hmm_against_exhaustive_prefix_posteriors(self):
        observations = np.array([-.9, .8, 1.7, -.2, .1, 2.])
        for initial in (.02, .38, .93):
            for m0, m1 in ((-.5, 1.1), (.9, -.8)):
                with self.subTest(initial=initial, means=(m0, m1)):
                    args = (.21, .12, initial, m0, m1, .7)
                    _, posterior, _ = finite_filters(observations, [np.arange(6)], *args)
                    expected = [enumerated_posterior(observations[:t+1], *args) for t in range(6)]
                    assert_allclose(posterior, expected, rtol=2e-13, atol=2e-14)

    def test_interleaved_trajectories_reset_all_filter_states(self):
        x = np.array([2., -.4, .1, 1.2, -.8, .6, .9])
        groups = np.array([7, 2, 7, 9, 2, 7, 9])
        steps = np.array([2, 1, 0, 1, 0, 1, 0])
        sequences = paths(groups, steps)
        self.assertEqual([s.tolist() for s in sequences], [[4, 1], [2, 5, 0], [6, 3]])
        args = (.13, .22, .81, -.2, 1.4, .65)
        combined = finite_filters(x, sequences, *args)
        combined_controls = attribution_filters(x, sequences, *args, .24)
        combined_ewma = ewma(x, sequences, .61)
        for ids in sequences:
            local_sequence = [np.arange(len(ids))]
            local = finite_filters(x[ids], local_sequence, *args)
            controls = attribution_filters(x[ids], local_sequence, *args, .24)
            for whole, isolated in zip(combined, local):
                assert_allclose(whole[ids], isolated, atol=0., rtol=0.)
            for whole, isolated in zip(combined_controls, controls):
                assert_allclose(whole[ids], isolated, atol=0., rtol=0.)
            assert_allclose(combined_ewma[ids], ewma(x[ids], local_sequence, .61), atol=0., rtol=0.)
        # Group iteration order cannot carry a previous trajectory's state.
        for normal, reverse in zip(combined, finite_filters(x, sequences[::-1], *args)):
            assert_allclose(normal, reverse, atol=0., rtol=0.)

    def test_memoryless_control_is_single_observation_projection(self):
        x = np.array([.7, -.5, 1.9, .2, -.3])
        lam, eps, initial, m0, m1, variance = .14, .19, .87, -.3, 1.4, .6
        args = (lam, eps, initial, m0, m1, variance)
        seqs = [np.array([0, 2, 4]), np.array([1, 3])]
        linear, _, _ = finite_filters(x, seqs, *args)
        memoryless, _ = attribution_filters(x, seqs, *args, .31)
        for ids in seqs:
            self.assertEqual(memoryless[ids[0]], linear[ids[0]])
            _, _, mean, covariance = state_moments(len(ids), lam, eps, initial)
            delta = m1-m0
            v = covariance.diagonal()
            expected = mean + delta*v/(delta**2*v+variance)*(x[ids]-m0-delta*mean)
            assert_allclose(memoryless[ids], expected, atol=2e-15)

    def test_fixed_gain_against_unrolled_affine_kernel(self):
        x = np.array([-.2, 1.1, .5, 2.3, -.9])
        for m0, m1 in ((-.3, 1.2), (.8, -.7)):
            for rho in (0., .27, .65):
                with self.subTest(means=(m0, m1), rho=rho):
                    lam, eps, initial = .12, .18, .79
                    nu, delta = 1-lam-eps, m1-m0
                    gain = (1-rho/nu)/delta
                    _, fixed = attribution_filters(x, [np.arange(5)], lam, eps, initial, m0, m1, .8, rho)
                    expected = []
                    for t in range(5):
                        # First prior is p_first, with no additional transition.
                        value = rho**t * (rho/nu)*initial
                        value += gain * sum(rho**(t-k)*(x[k]-m0) for k in range(t+1))
                        value += (rho/nu)*lam * sum(rho**j for j in range(t))
                        expected.append(value)
                    assert_allclose(fixed, expected, atol=2e-15, rtol=2e-14)


class WeightedAucTests(unittest.TestCase):
    def test_tie_blocks_against_explicit_group_replication(self):
        rng = np.random.default_rng(7103)
        labels = np.array([1, 0, 1, 0, 0, 1, 1, 0, 1, 0])
        scores = np.array([2., 1., 1., 0., 2., 2., 0., 1., 3., 3.])
        groups = np.array([0, 1, 2, 0, 3, 1, 4, 2, 4, 3])
        for iteration in range(40):
            order = rng.permutation(len(labels))
            multiplicity = rng.integers(0, 5, size=5)
            with self.subTest(iteration=iteration):
                actual = weighted_auc(auc_precompute(labels[order], scores[order], groups[order]), multiplicity)
                expected = replicated_pair_auc(labels, scores, groups, multiplicity)
                assert_allclose(actual, expected, atol=2e-15, equal_nan=True)

    def test_all_ties_and_absent_class(self):
        labels = np.array([0, 0, 1, 1])
        groups = np.array([0, 0, 1, 1])
        pre = auc_precompute(labels, np.ones(4), groups)
        self.assertEqual(weighted_auc(pre, np.array([2, 3])), .5)
        for multiplicity in (np.array([0, 0]), np.array([0, 4]), np.array([3, 0])):
            self.assertTrue(np.isnan(weighted_auc(pre, multiplicity)))


class ColoredMomentChecks(unittest.TestCase):
    def test_stationary_ar1_initialization_covariance(self):
        # Exact impulse-response covariance of the simulation's construction.
        for alpha in (0., .4, .75, .9):
            scales = np.full(12, np.sqrt(1-alpha**2))
            scales[0] = 1.
            transform = lfilter([1.], [1., -alpha], np.diag(scales), axis=0)
            expected = alpha**np.abs(np.arange(12)[:, None]-np.arange(12))
            assert_allclose(transform @ transform.T, expected, atol=5e-16)

    def test_colored_moments_against_state_variance_system_and_noise_double_sum(self):
        lam, eps, d = .2, .05, .7
        transition = np.array([[1-lam, lam], [eps, 1-eps]])
        nu, pi = 1-lam-eps, lam/(lam+eps)
        rhos = np.array([0., .25, .65, .9])
        means, white_variances = exact_moments(rhos, lam, eps, d)
        for alpha in (0., .4, .75, .9):
            colored = white_variances + 2*d/(1-rhos**2)*2*alpha*rhos/(1-alpha*rhos)
            for j, rho in enumerate(rhos):
                # Independent 2x2 conditional-variance system for the latent path.
                rhs = rho**2*4*np.array([lam*(1-lam), eps*(1-eps)])/(1-rho*nu)**2
                path_variance = np.linalg.solve(np.eye(2)-rho**2*transition, rhs)
                k = np.arange(500)
                kernel = rho**k
                noise_variance = 2*d*(kernel @ (alpha**np.abs(k[:, None]-k)) @ kernel)
                expected_variance = d*d*path_variance+noise_variance
                expected_mean = d*((2*pi-1)/(1-rho)+(2*np.arange(2)-1-(2*pi-1))/(1-rho*nu))
                assert_allclose(colored[:, j], expected_variance, rtol=3e-14, atol=2e-14)
                assert_allclose(means[:, j], expected_mean, atol=2e-14)


if __name__ == "__main__":
    unittest.main()
