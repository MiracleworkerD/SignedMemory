"Regression checks for the signed SNR's declared constant-score convention."
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
from numpy.testing import assert_allclose
from evaluate_snr_bridge import signed_snr, moments_bootstrap


def test_nonbinary_constant_unequal_class_sizes():
    y=np.r_[np.zeros(17),np.ones(36)]
    s=np.full(len(y),0.2345)
    assert signed_snr(y,s)==0.
    assert np.isnan(signed_snr(y,np.where(y==1,.6789,.2345)))
    assert np.isnan(signed_snr(y[:18],s[:18]))


def test_weighted_constant_and_variable_scores_match_replication():
    y=np.r_[np.zeros(17),np.ones(36)]
    g=np.arange(len(y))//3
    rng=np.random.default_rng(20260912)
    scores=np.column_stack([np.full(len(y),.2345),rng.normal(size=len(y))+y])
    multiplicity=rng.integers(1,4,size=(10,int(g.max())+1))
    got,_=moments_bootstrap(y,scores,g,multiplicity)
    for b,m in enumerate(multiplicity):
        ids=np.repeat(np.arange(len(y)),m[g])
        expected=[signed_snr(y[ids],s[ids]) for s in scores.T]
        assert_allclose(got[b],expected,atol=1e-12,rtol=1e-12)


if __name__ == "__main__":
    test_nonbinary_constant_unequal_class_sizes()
    test_weighted_constant_and_variable_scores_match_replication()
    print("2 SNR bridge regression checks passed")
