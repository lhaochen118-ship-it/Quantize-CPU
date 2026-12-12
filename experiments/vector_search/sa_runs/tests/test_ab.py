"""Known-answer checks for dirs_ab helpers (run: python3 -m experiments.vector_search.sa_runs.tests.test_ab)."""
import numpy as np
from experiments.vector_search.sa_runs.directions import Ctx
from experiments.vector_search.sa_runs import dirs_ab as ab
from qvs.core import eig_desc


def main():
    C = Ctx("synth:d=24,n=6000", 0)
    # shift metrics: identical distributions give ~0 shift
    m = ab.shift_metrics(C.Sx, C.mu, C.Sx + np.outer(C.mu, C.mu), C.mu, C.deltas)
    assert abs(m["tr_sym"]) < 1e-6 and abs(m["kl_gauss"]) < 1e-6 and m["subspace_gap"] < 1e-6 and m["mat_dist"] < 1e-9, m
    # sq_in_basis with the PCA basis = pca_qaware (same bits, same scores up to block-rotation seed)
    _, T = eig_desc(C.Sx); T_ = int(2 * C.d)
    e1 = ab.sq_in_basis(C, T, T_, np.random.default_rng(0)); e2 = C.enc("pca_qaware", 2.0)
    assert np.array_equal(np.sort(e1.bits), np.sort(e2.bits)), (e1.bits, e2.bits)
    r1, _ = ab.kval(C, e1); r2, _ = ab.kval(C, e2)
    assert abs(r1[0]["r10"] - r2[0]["r10"]) < 0.03, (r1[0]["r10"], r2[0]["r10"])
    # qctx with unchanged queries reproduces the ground truth
    S = ab.qctx(C, C.Qc, C.Qv, C.Qt)
    assert (S.gt[:, :10] == C.gt[:, :10]).mean() > 0.99 and S.X is C.X
    print("test_ab OK", r1[0]["r10"], r2[0]["r10"])


if __name__ == "__main__":
    main()
