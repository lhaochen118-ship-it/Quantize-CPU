"""Checks of family BF (bf_env prober + dirs_bf harness). Offline: no network, nothing installed.
Run: python3 -m experiments.vector_search.sa_runs.tests.test_bf   (or pytest on this file)
1. the prober never raises: missing packages, failing pip / git (monkeypatched run_cmd), unknown executables, timeouts,
   an exception inside a probe step; BF_NO_INSTALL gives not_installed / no_location rows; the matrix marks every
   baseline unsupported with a reason.
2. memory accounting functions (hand-computed values, non-divisible d, faiss code-size consistency, Unsupported).
3. gate_bf on synthetic rows (pass / fail / not evaluable).
4. harness end-to-end with FAKE faiss / scann modules (numpy stand-ins with the same API subset): BF01 rows (tune,
   final, proxy, proxy_check), BF02 contrasts at equal bits_total, gate passes. This tests the glue, not the libraries.
5. end-to-end with the REAL faiss: skipped when faiss is not importable."""
import os, sys, types, tempfile, importlib
import numpy as np

os.environ.setdefault("JOB_OUT", tempfile.mkdtemp(prefix="test_bf_"))
from experiments.vector_search.sa_runs import bf_env
from experiments.vector_search.sa_runs import dirs_bf as bf
from experiments.vector_search.sa_runs.directions import Ctx
from experiments.vector_search.sa_runs.dirs_v import PQ, rabitq_decode


# ------------------------------------------------------------------ 1. prober
def _fake_cands():
    return (dict(key="nopkg", title="t", paper="p", pip="bf-nonexistent-package-xyz", module="bf_nonexistent_module_xyz",
                 repo="https://example.invalid/none.git", verified=False, attrs=("A",)),
            dict(key="noloc", title="t", paper="p", pip=None, module=None, repo=None, verified=False, attrs=()),
            dict(key="numpy_like", title="t", paper="p", pip="numpy", module="numpy", repo=None, verified=True, attrs=("dot", "nope")))


def test_prober_never_raises():
    real_run, real_c = bf_env.run_cmd, bf_env.CANDIDATES
    calls = []

    def fake_run(cmd, timeout, cwd=None):
        calls.append(cmd)
        if "pip" in cmd: return dict(rc=1, out="", err="ERROR: no network (test)", secs=0.0, timed_out=False, full_out="")
        if cmd[0] == "git": return dict(rc=128, out="", err="fatal: unable to access (test)", secs=0.0, timed_out=False, full_out="")
        return real_run(cmd, timeout, cwd)                           # the local import probe runs for real
    out = os.path.join(tempfile.mkdtemp(prefix="bfp_"), "env.json")
    try:
        bf_env.CANDIDATES = _fake_cands(); bf_env.run_cmd = fake_run
        res = bf_env.probe(no_install=False, out=out)
        c = res["candidates"]
        assert c["nopkg"]["status"] == "install_failed" and "unable to access" in c["nopkg"]["reason"], c["nopkg"]
        assert c["noloc"]["status"] == "no_location" and "not substituted" in c["noloc"]["reason"]
        assert c["numpy_like"]["status"] == "available" and c["numpy_like"]["install_mode"] == "preinstalled"
        assert c["numpy_like"]["attrs"] == {"dot": True, "nope": False} and c["numpy_like"]["version"]
        assert any("--no-deps" in x for x in calls), "second pip attempt (--no-deps) missing"
        assert any("--upgrade" in x for x in calls), "preinstalled module lacking a symbol: upgrade attempt missing"
        assert res["host"]["pypi_reachable"] is False                    # fake pip fails
        assert "lacks" in c["numpy_like"]["reason"] or any("upgrade" in s["step"] for s in c["numpy_like"]["steps"])
        assert os.path.isfile(out)
        res2 = bf_env.probe(no_install=True, out=out)
        assert res2["candidates"]["nopkg"]["status"] == "not_installed" and res2["no_install"] is True

        def boom(*a, **k): raise RuntimeError("unexpected failure inside a step")
        bf_env.run_cmd = boom
        r3 = bf_env.probe(no_install=False, out=out)                  # every candidate errors inside: still no raise
        assert r3["candidates"]["nopkg"]["status"] == "probe_error", r3["candidates"]["nopkg"]
    finally:
        bf_env.run_cmd, bf_env.CANDIDATES = real_run, real_c
    r = bf_env.run_cmd(["bf-no-such-executable-xyz"], 5); assert r["rc"] is None and r["err"]
    r = bf_env.run_cmd([sys.executable, "-c", "import time; time.sleep(5)"], 0.5); assert r["timed_out"] and r["rc"] is None
    p = bf_env.import_probe("bf_nonexistent_module_xyz"); assert p["ok"] is False and "ModuleNotFoundError" in p["error"]
    # the real table with installs disabled: every harness baseline is unsupported with a reason
    res = bf_env.probe(no_install=True, out=out)
    have = {k for k, v in res["candidates"].items() if v["status"] == "available"}
    for row in res["matrix"]:
        assert row["status"] in ("supported", "unsupported") and (row["status"] == "supported" or row["reason"])
        if bf_env.BASELINES[row["baseline"]]["cand"] not in have: assert row["status"] == "unsupported", row
    assert set(bf_env.BASELINES) >= set(bf.HARNESS) and all(bf_env.BASELINES[h]["harness"] for h in bf.HARNESS)
    assert set(bf.RUNNERS) == set(bf.HARNESS)
    print("prober OK")


# ------------------------------------------------------------------ 2. accounting
def test_accounting():
    a = bf.acct_pq(200, 50, 8, 0); assert (a["bits_code"], a["bits_side_item"], a["bits_total"], a["global_floats"]) == (400, 0, 400, 256 * 200)
    a = bf.acct_pq(97, 24, 4, 1)                                    # nsub 48, dp 144, ds 3
    assert (a["bits_code"], a["global_floats"]) == (192, 16 * 144 + 97)
    a = bf.acct_opq(1536, 384); assert a["bits_code"] == 3072 and a["global_floats"] == 256 * 1536 + 1536 ** 2 + 1536
    a = bf.acct_sq(97, 4); assert (a["bits_code"], a["bits_side_item"], a["bits_total"], a["global_floats"]) == (388, 4, 392, 194)
    assert bf.acct_sq(200, 4, uniform=True)["global_floats"] == 2
    a = bf.acct_rabitq(200, 1, 25 + 8, rot=1); assert (a["bits_code"], a["bits_side_item"], a["global_floats"]) == (200, 64, 200 + 200 ** 2)
    try:
        bf.acct_rabitq(200, 2, 33, rot=0); raise AssertionError("expected Unsupported")
    except bf.Unsupported:
        pass
    a = bf.acct_scann(97, 2); assert (a["bits_code"], a["global_floats"]) == (4 * 49, 16 * 2 * 49)
    a = bf.acct_scann(200, 4); assert a["bits_code"] == 800 and bf.amortised(a, 3200) == 800 + 32.0 * 3200 / 3200
    for d in (37, 97, 200, 1536):
        for B in (1, 2, 3, 4):
            nb = max(1, int(np.floor(B * d / 8 + 1e-9)))
            for nbits in (8, 4):
                assert bf.acct_pq(d, nb, nbits, 0)["bits_total"] == 8 * nb           # equal to the PQ target, any d
    a = bf.acct_tq(200, 2, 50 + 25 + 8, rot=1, centred=0)
    assert (a["bits_code"], a["bits_side_item"], a["bits_total"], a["global_floats"]) == (400, 264, 664, 200 * 200)
    try:
        bf.acct_tq(200, 3, 50, 0, 0); raise AssertionError("expected Unsupported")
    except bf.Unsupported:
        pass
    assert bf.acct_opq_c(200, 50, 4, 0)["bits_code"] == 400 and bf.acct_opq_c(200, 50, 4, 0)["global_floats"] == 16 * 200 + 200 ** 2
    assert bf.acct_opq_c(200, 50, 8, 1) == bf.acct_opq(200, 50)
    print("accounting OK")


# ------------------------------------------------------------------ 3. gate
def test_gate():
    T = "dir_BF01_x_s0"
    mat = [dict(tag=T, summary="plan", direction="BF01", planned="2:faiss_pq", proxied="2:faiss_pq"),
           dict(tag=T, summary="done", direction="BF01"),
           dict(tag=T, impl="proxy", stage="final", status="ok", baseline="faiss_pq", B=2),
           dict(tag=T, summary="matrix", baseline="faiss_pq", status="supported", no_install=False)]
    ok = [dict(tag=T, impl="official", stage="final", status="ok", baseline="faiss_pq", B=2)]
    chk = [dict(tag=T, summary="proxy_check", baseline="faiss_pq", B=2, verdict="match")]
    g = bf.gate_bf([r for r in mat if r.get("summary") != "done"] + ok + chk)            # crashed job: no done row
    assert not g["evaluable"] and not g["passed"] and g["details"]["missing"], g
    g = bf.gate_bf(mat + chk); assert not g["evaluable"] and not g["passed"], g          # planned pair without a final row
    g = bf.gate_bf([r for r in mat if r.get("impl") != "proxy"] + ok + chk); assert not g["evaluable"], g   # proxy row missing
    g = bf.gate_bf([r for r in mat + ok + chk if r.get("summary") != "plan"]); assert not g["evaluable"], g  # no plan row
    c2 = [dict(r, tag="other") for r in mat if r.get("summary") == "plan"]               # second job, incomplete
    g = bf.gate_bf(mat + ok + chk + c2); assert not g["evaluable"], g
    g = bf.gate_bf(mat + ok + chk); assert g["passed"] and g["evaluable"], g
    g = bf.gate_bf(mat + ok); assert not g["passed"] and g["evaluable"]
    g = bf.gate_bf(mat + [dict(tag=T, impl="official", stage="final", status="unsupported", baseline="faiss_pq", B=2)])
    assert not g["passed"] and g["evaluable"], g
    g = bf.gate_bf([dict(m, no_install=True) for m in mat] + ok + chk); assert not g["evaluable"] and not g["passed"]
    g = bf.gate_bf([]); assert g == dict(passed=False, evaluable=False, details=g["details"])
    off = [dict(summary="host", host_pypi_reachable=False)]                  # installs allowed, PyPI unreachable
    g = bf.gate_bf(off + mat + ok); assert not g["passed"] and not g["evaluable"], g
    g = bf.gate_bf(off + mat + ok + chk); assert g["passed"] and g["evaluable"], g   # preinstalled official ran: still decided
    print("gate OK")


# ------------------------------------------------------------------ 4. fake libraries
class _Flat:
    metric = 0

    def __init__(self):
        self.parts = []; self._Y = None

    def Y(self):
        if self._Y is None or len(self._Y) != sum(len(p) for p in self.parts): self._Y = np.concatenate(self.parts)
        return self._Y

    def reconstruct_n(self, s, ni):
        return self.Y()[s:s + ni].copy()

    def search(self, q, k):
        S = np.asarray(q, np.float32) @ self.Y().T; I = np.argsort(-S, 1, kind="stable")[:, :k]
        return np.take_along_axis(S, I, 1), I

    def sa_code_size(self):
        return self.code_size


class FIndexPQ(_Flat):
    def __init__(self, d, M, nbits, metric=0):
        super().__init__(); self.d, self.M, self.nbits = d, M, nbits; self.code_size = -(-M * nbits // 8)
        self.pq = types.SimpleNamespace(cp=types.SimpleNamespace(niter=25))

    def train(self, x):
        self._q = PQ(self.M, self.nbits, iters=max(1, self.pq.cp.niter // 25), seed=0).fit(np.asarray(x, np.float32))

    def add(self, x):
        self.parts.append(self._q.decode(self._q.encode(np.asarray(x, np.float32))))


class FIndexPQFastScan(FIndexPQ):
    pass


class FRot:
    def __init__(self, d, M=None):
        self.d, self.R, self.niter = d, None, 50

    def init(self, seed):
        self.R = np.linalg.qr(np.random.default_rng(seed).standard_normal((self.d, self.d)))[0].astype(np.float32)

    def train(self, x):
        if self.R is None: self.init(12345)

    def apply(self, x):
        return np.asarray(x, np.float32) @ self.R


class FPre:
    def __init__(self, tr, idx):
        self.tr, self.idx = tr, idx

    def train(self, x): self.tr.train(x); self.idx.train(self.tr.apply(x))
    def add(self, x): self.idx.add(self.tr.apply(x))
    def search(self, q, k): return self.idx.search(self.tr.apply(q), k)
    def reconstruct_n(self, s, ni): return self.idx.reconstruct_n(s, ni) @ self.tr.R.T
    def sa_code_size(self): return self.idx.sa_code_size()


class FSQ:
    QT_4bit, QT_6bit, QT_8bit, QT_4bit_uniform, QT_8bit_uniform = 4, 6, 8, 104, 108
    RS_minmax, RS_meanstd, RS_quantiles, RS_optim = 0, 1, 2, 3


for _b in (1, 2, 3, 4, 8): setattr(FSQ, f"QT_{_b}bit_tqmse", 200 + _b)          # fake faiss >= 1.16 qtypes
for _b in (2, 3, 4, 5): setattr(FSQ, f"QT_{_b}bit_tq", 300 + _b)
for _b in range(1, 9): setattr(FSQ, f"QT_{_b}bit_eden", 400 + _b)


class FIndexSQ(_Flat):
    def __init__(self, d, qt, metric=0):
        super().__init__(); self.bits = qt % 100; self.code_size = -(-self.bits * d // 8)
        if qt // 100 == 3: self.code_size = -(-(self.bits + 1) * d // 8) + 8          # fake "full TurboQuant": + QJL bit + factors
        self.sq = types.SimpleNamespace(rangestat=0, rangestat_arg=0.0)

    def train(self, x):
        self.lo = x.min(0); self.df = np.maximum(x.max(0) - self.lo, 1e-30)

    def add(self, x):
        L = 2 ** self.bits - 1; z = np.clip((x - self.lo) / self.df, 0, 1)
        self.parts.append((self.lo + (np.floor(z * L) + 0.5) / L * self.df).astype(np.float32))


class FIndexRaBitQ(_Flat):
    def __init__(self, d, metric=0, nb_bits=1):
        super().__init__(); self.nb_bits, self.qb, self.centered = nb_bits, 0, False; self.code_size = -(-d * nb_bits // 8) + 8

    def train(self, x):
        self.mu = x.mean(0)

    def add(self, x):
        self.parts.append(rabitq_decode(x - self.mu, self.nb_bits)[0] + self.mu)


def fake_faiss():
    m = types.ModuleType("faiss"); m.__version__ = "fake-0"; m.METRIC_INNER_PRODUCT = 0
    m.IndexPQ, m.IndexPQFastScan, m.OPQMatrix, m.IndexPreTransform = FIndexPQ, FIndexPQFastScan, FRot, FPre
    m.ScalarQuantizer, m.IndexScalarQuantizer, m.IndexRaBitQ = FSQ, FIndexSQ, FIndexRaBitQ
    m.RandomRotationMatrix = lambda a, b: FRot(a)
    return m


class _SB:
    def __init__(self, db, k, dist):
        assert dist == "dot_product"; self.db = np.asarray(db, np.float32)

    def score_ah(self, dpb, anisotropic_quantization_threshold=None, training_sample_size=None, training_iterations=10):
        assert anisotropic_quantization_threshold > 0 and training_sample_size > 0; self.step = 0.05 * dpb; return self

    def build(self):
        self.Y = np.round(self.db / self.step) * self.step; return self

    def search_batched(self, Q, final_num_neighbors):
        S = np.asarray(Q, np.float32) @ self.Y.T; I = np.argsort(-S, 1, kind="stable")[:, :final_num_neighbors]
        return I.astype(np.uint32), np.take_along_axis(S, I, 1)


def fake_scann():
    m = types.ModuleType("scann"); m.__version__ = "fake-0"; m.scann_ops_pybind = types.SimpleNamespace(builder=_SB); return m


def fake_env():
    fa = ("IndexPQ", "IndexPQFastScan", "OPQMatrix", "IndexPreTransform", "IndexScalarQuantizer", "ScalarQuantizer",
          "RandomRotationMatrix", "IndexRaBitQ")
    cands = dict(
        faiss=dict(key="faiss", status="available", reason="", module="faiss", pip="faiss-cpu", version="fake-0", verified=True,
                   attrs={a: True for a in fa}, rabitq_1bit=True, rabitq_multibit=True, sq_qtypes=[q for q in dir(FSQ) if q.startswith("QT_")],
                   compile_options="FAKE", install_mode="preinstalled"),
        scann=dict(key="scann", status="available", reason="", module="scann", pip="scann", version="fake-0", verified=True,
                   attrs={"scann_ops_pybind": True}, install_mode="preinstalled"))
    return dict(no_install=False, host=dict(python="x"), pins=[], candidates=cands, matrix=bf_env.baseline_matrix(cands))


def _with_fakes(fn):
    saved = {k: sys.modules.get(k) for k in ("faiss", "scann")}; ens = bf_env.ensure
    envk = {k: os.environ.get(k) for k in ("BF_PROXY_OPQ_OUTER", "BF_B", "BF_BASE")}
    try:
        sys.modules["faiss"], sys.modules["scann"] = fake_faiss(), fake_scann(); env = fake_env()
        bf_env.ensure = lambda no_install=None: env; os.environ["BF_PROXY_OPQ_OUTER"] = "2"
        return fn()
    finally:
        bf_env.ensure = ens
        for k, v in saved.items():
            if v is None: sys.modules.pop(k, None)
            else: sys.modules[k] = v
        for k, v in envk.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v


NC = dict(faiss_pq=8, faiss_opq=8, faiss_pq_fastscan=4, faiss_sq=6, faiss_rabitq=12, scann_ah=8, faiss_tqmse=4, faiss_tq=4, faiss_eden=4)


def test_harness_with_fake_libs():
    def run():
        C = Ctx("synth:d=37,n=5000", 0); C.tag = "test_bf01"; bf.bf01(C); rows = list(C.rows)
        fin = {(r["B"], r["baseline"]): r for r in rows if r.get("impl") == "official" and r.get("stage") == "final"}
        for B in (2, 4):
            for b in bf.HARNESS:
                r = fin[(B, b)]
                if (B, b) in ((2, "faiss_sq"), ):
                    assert r["status"] == "unsupported" and "qtype" in r["reason"], r; continue
                assert r["status"] == "ok", r
                assert r["bits_total"] == r["bits_code"] + r["bits_side_item"] and 0 <= r["r10"] <= 1 and r["pkg_version"] == "fake-0"
                assert r["score_path"] in ("decode", "search") and r["query_ms"] is not None
                if r["score_path"] == "decode": assert r["search_agree10"] > 0.95, r
                if b in ("faiss_pq", "faiss_opq", "faiss_pq_fastscan", "scann_ah"): assert r["bits_total"] <= r["target_bits"] + 8, r
                assert r["n_cands"] == NC[b], (b, r["n_cands"])
                if b in bf.TQ_FAM: assert r["bits_total"] == 8 * r["code_size_bytes"] and r["package"] == "faiss-cpu" and "NOT" in r["impl_note"]
        chk = [r for r in rows if r.get("summary") == "proxy_check"]
        assert len(chk) == 11 and all(r["verdict"] for r in chk), len(chk)
        sq4 = [r for r in chk if r["baseline"] == "faiss_sq" and r["B"] == 4][0]
        assert sq4["equal_bits"] and abs(sq4["delta_r10"]) < 1e-9, sq4             # fake SQ == proxy SQ formula exactly
        assert len([r for r in rows if r.get("impl") == "proxy" and r.get("status") == "ok"]) == 12
        assert sum(1 for r in rows if r.get("stage") == "tune") == sum(NC.values()) * 2 - NC["faiss_sq"]
        g = bf.gate_bf(rows); assert g["passed"] and g["evaluable"], g
        cut = [r for r in rows if not (r.get("impl") == "official" and r.get("stage") == "final" and r.get("baseline") == "faiss_tq")]
        g = bf.gate_bf(cut); assert not g["evaluable"] and not g["passed"], g          # one final row lost -> not evaluable
        ok2, miss, nj = bf.gate_complete(rows, "BF01"); assert ok2 and nj == 1 and not miss
        os.environ["BF_B"] = "2"; os.environ["BF_BASE"] = "faiss_pq,faiss_rabitq,scann_ah"
        C.tag = "test_bf02"; C.rows, C.arrs = [], {}; bf.bf02(C); rows = list(C.rows)
        con = [r for r in rows if r.get("contrast")]
        assert len(con) == 9 and all(r["bits_total_a"] == r["bits_total_b"] for r in con), con
        ours = [r for r in rows if r.get("impl") == "ours"]
        assert {r["arm"] for r in ours} == {"joint (kappa=1)", "joint (kappa on Q_val)", "joint+"}
        assert bf.gate_complete(rows, "BF02")[0]
        offb = {r["baseline"]: r["bits_total"] for r in rows if r.get("impl") == "official" and r.get("stage") == "final"}
        assert {r["bits_total"] for r in ours} == set(offb.values()), (offb, {r["bits_total"] for r in ours})
        return rows
    _with_fakes(run); print("fake-library harness OK")


# ------------------------------------------------------------------ 5. real faiss (skipped offline)
def _have_faiss():
    try:
        importlib.import_module("faiss"); return True
    except ImportError:
        return False


def test_real_faiss_e2e():
    if not _have_faiss():
        import pytest
        pytest.skip("faiss not importable")
    _real_faiss_e2e()


def _real_faiss_e2e():
    envk = {k: os.environ.get(k) for k in ("BF_B", "BF_BASE", "BF_PROXY_OPQ_OUTER", "BF_NO_INSTALL")}
    try:
        os.environ.update(BF_B="2", BF_BASE="faiss_pq,faiss_opq,faiss_rabitq", BF_PROXY_OPQ_OUTER="2", BF_NO_INSTALL="1")
        bf_env._CACHE.clear(); C = Ctx("synth:d=37,n=5000", 0); C.tag = "test_bf_real"; bf.bf01(C)
        ok = [r for r in C.rows if r.get("impl") == "official" and r.get("stage") == "final" and r.get("status") == "ok"]
        assert ok, [r for r in C.rows if r.get("impl") == "official" and r.get("stage") == "final"]
        for r in ok:
            if r["score_path"] == "decode": assert r["search_agree10"] > 0.95, r
    finally:
        for k, v in envk.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
    print("real faiss e2e OK")


def main():
    test_accounting(); test_gate(); test_prober_never_raises(); test_harness_with_fake_libs()
    if _have_faiss(): _real_faiss_e2e()
    else: print("SKIP real faiss e2e (faiss not importable)")
    print("test_bf OK")


if __name__ == "__main__":
    main()
