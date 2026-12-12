"""Unit checks for dirs_ae (run: python3 -m experiments.vector_search.sa_runs.tests.test_ae from the repo root).
1. jplus with default parts == dirs_w.joint_plus (same choices, same recall).
2. exact channel: unquantised remainder + channel reproduces the exact scores (recall 1).
3. folded linear decoders give the same scores as materialised ones.
4. greedy4 spends exactly the budget; mu-law quantiser is monotone and bounded."""
import os, tempfile
import numpy as np

os.environ.setdefault("JOB_OUT", tempfile.mkdtemp(prefix="test_ae_"))
from experiments.vector_search.sa_runs.directions import Ctx
from experiments.vector_search.sa_runs import dirs_ae as ae
from experiments.vector_search.sa_runs.dirs_w import joint_plus, calib_top


def main():
    C = Ctx("synth:d=24,n=6000", 0); C.tag = "test_ae"
    cal = calib_top(C, nq=300); T = 2 * C.d
    W = joint_plus(C, T, cal, log=False); J = ae.jplus(C, T, cal, log=False)
    assert W["final"][0] == J["final"].m, (W["final"][0], J["final"].m)
    assert W["clip"][1] == float(J["clip"].split("=")[1]) and W["lam"] == J["lam"] and W["fk"] == (J["fk"][0] if J["fk"] else None)
    assert np.allclose(W["final"][1], J["final"].rt)
    print("jplus == joint_plus ok", J["final"].m["r10"], J["clip"], J["lam"], J["fk"])

    P = ae.qmean_dir(C)[0]; e, Pf, c = ae.chan_code(C, P, T - 32)
    Yc = np.c_[ae.yfull(e, C.X), c]; A = ae.chan_ev(C, e, Yc, Pf, T)
    assert A.m["r10"] > 0.999 and A.m["r10_val"] > 0.999, A.m
    print("exact channel + exact remainder ok", A.m["r10"])

    rng = np.random.default_rng(0); Yh = rng.standard_normal((500, 24)).astype(np.float32); Ys = Yh + 0.1 * rng.standard_normal(Yh.shape).astype(np.float32)
    Qm = rng.standard_normal((7, 24)).astype(np.float32)
    for fit in (ae.post_lin(1e-4), ae.post_diag()):
        app, info = fit(C, e, Ys, Yh); Mm, cc = info["lin"]
        assert np.allclose(Qm @ app(Yh).T, (Qm @ Mm.T) @ Yh.T + (Qm @ cc)[:, None], atol=1e-3)
    e.bits = np.r_[np.ones(20, int), np.zeros(4, int)]; Yh[:, 20:] = 0
    app, info = ae.post_zero(1e-2)(C, e, Ys, Yh); Mf, cf = info["lin"]
    assert np.allclose(Qm @ app(Yh).T, (Qm @ Mf.T) @ Yh.T + (Qm @ cf)[:, None], atol=1e-3)
    print("folded decoders ok")

    p = rng.random(1000); errs = {b: rng.random(1000) / b for b in (1, 2, 3, 4)}
    for bud in (0, 300, 1000, 2500):
        b = ae.greedy4(p, errs, bud, True); assert int(b.sum()) - 1000 == bud and b.max() <= 4
    y = np.linspace(-3, 3, 1001).astype(np.float32); q = ae.mulaw_q(y, 3, 2.0, 32.0)
    assert np.all(np.diff(q) >= 0) and np.abs(q).max() <= 2.0 + 1e-5 and len(np.unique(q)) == 8
    print("greedy4 / mulaw ok")


if __name__ == "__main__":
    main()
