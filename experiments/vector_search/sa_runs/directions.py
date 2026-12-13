"""Runner for the 100 research directions (research_plan/DIRECTIONS_100.md). One job = (data, direction id, seed).
Every direction is a function f(C) -> None registered with @D("A01", "short title"); it calls C.row(...) per result.
The shared context C holds the data splits, exact ground truth, moments and evaluation helpers, so a direction only
codes what is new. Protocol (§53): choose on Q_val, report on Q_test; anything that touches Q_test is labelled.
python -m experiments.vector_search.sa_runs.directions --data t2i --dir A01 --seed 0"""
import argparse, re, time, numpy as np
from .data import load, log, out_dir, dump, clip_table
from qvs.core import second_moment
from qvs.sa import topk, recall_rows, gather_scores, scaled, build_any, boundary_sigma

REG = {}


def D(did, title):
    def deco(f):
        REG[did] = (title, f); return f
    return deco


class Ctx:
    def __init__(self, data, seed, ntest=2000, nitems=0, nana=1000):
        self.data, self.seed, self.t0 = data, seed, time.time()
        X, Qc, Qv, Qt, gt, sub = load(data, ntest, seed, nitems)
        self.X, self.Qc, self.Qv, self.Qt = X, Qc, Qv, Qt
        self.n, self.d = X.shape
        self.mu = X.mean(0).astype(np.float64)
        self.Sx = second_moment(X, self.mu); self.Sq = second_moment(Qc)
        self.alphas, self.deltas = clip_table()
        self.gt = gt if gt is not None else topk(Qt, X, 100)[0]
        self.gv = topk(Qv, X, 100)[0]
        self.Qall = np.ascontiguousarray(np.concatenate([Qv, Qt])); self.nv = len(Qv)
        self.nana = min(nana, len(Qt)); self._ex = None
        self.rows, self.arrs, self.tag = [], {}, None
        log("ctx ready", self.n, self.d, f"{time.time() - self.t0:.0f}s")

    # ---- exact top-300 (scores) of the analysis queries test[:nana]
    @property
    def ex(self):
        if self._ex is None:
            self._ex = topk(self.Qt[:self.nana], self.X, 300)
        return self._ex

    def enc(self, method, B, kappa=1.0, seed=None, extra=None):
        rng = np.random.default_rng(self.seed if seed is None else seed)
        return scaled(build_any(method, self.Sx, self.Sq, self.mu, B, self.alphas, self.deltas, rng, extra), kappa)

    def scores_fn(self, enc, Yh):
        """(Qm, Y, off) triple for topk on Qall."""
        return enc.qmap(self.Qall), Yh, self.Qall @ enc.muf

    def evaluate(self, I, name=None):
        """I: top-L (L >= 100) indices for Qall (val rows first). Returns standard metrics (+ per-query arrays)."""
        nv = self.nv; It = I[nv:]
        rv = recall_rows(I[:nv], self.gv, 10); rt = recall_rows(It, self.gt, 10)
        ex = gather_scores(self.Qt, self.X, It[:, :100]); rr = np.take_along_axis(It[:, :100], np.argsort(-ex, 1), 1)
        m = dict(r10_val=float(rv.mean() / 10), r10=float(rt.mean() / 10), r100=float(recall_rows(It, self.gt, 100).mean() / 100),
                 r1=float((It[:, 0] == self.gt[:, 0]).mean()), r10_rerank100=float(recall_rows(rr, self.gt, 10).mean() / 10))
        if name:
            self.arrs[f"{name}_rt"] = rt.astype(np.int8); self.arrs[f"{name}_rv"] = rv.astype(np.int8)
        return m

    def eval_enc(self, enc, Yh=None, name=None, L=100):
        Yh = enc.encode(self.X) if Yh is None else Yh
        Qm, Y, off = self.scores_fn(enc, Yh)
        I, _ = topk(Qm, Y, L, off)
        return self.evaluate(I, name), Yh

    def eval_scores(self, score_block, L=100, name=None):
        """score_block(Q, s, e) -> (len(Q), e-s) estimated scores for items s:e; generic (non-linear estimators)."""
        I = self.topk_generic(score_block, self.Qall, L)
        return self.evaluate(I, name)

    def topk_generic(self, score_block, Q, L, xchunk=1 << 17, qchunk=512):
        m = len(Q); I = np.empty((m, L), np.int64)
        for a in range(0, m, qchunk):
            q = Q[a:a + qchunk]; bv = bi = None
            for s in range(0, self.n, xchunk):
                S = np.asarray(score_block(q, s, min(self.n, s + xchunk)), np.float32)
                kk = min(L, S.shape[1]); p = np.argpartition(-S, kk - 1, 1)[:, :kk]; v = np.take_along_axis(S, p, 1); p = p + s
                if bv is None: bv, bi = v, p
                else:
                    bv = np.concatenate([bv, v], 1); bi = np.concatenate([bi, p], 1)
                    p2 = np.argpartition(-bv, L - 1, 1)[:, :L]; bv = np.take_along_axis(bv, p2, 1); bi = np.take_along_axis(bi, p2, 1)
            o = np.argsort(-bv, 1, kind="stable"); I[a:a + len(q)] = np.take_along_axis(bi, o, 1)
        return I

    def sigma_b(self, enc, Yh):
        Iex, Vex = self.ex
        Qa = self.Qt[:self.nana]
        E = gather_scores(enc.qmap(Qa), Yh, Iex, Qa @ enc.muf) - Vex
        sb, beta, rs = boundary_sigma(Vex, E)
        return sb, beta, E

    def row(self, **kw):
        r = dict(tag=self.tag, data=self.data, seed=self.seed, n=self.n, d=self.d, **kw)
        r = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}
        self.rows.append(r); log({k: v for k, v in r.items() if k not in ("tag", "data", "n", "d")})
        dump(f"{out_dir()}/{self.tag}.json", self.rows)
        if self.arrs: np.savez_compressed(f"{out_dir()}/{self.tag}.npz", **self.arrs)


SPLIT_ENV = ("BF_B", "BF_BASE", "DR_BS", "DR_MS", "CK_METHODS", "CK_BS", "MS_BS", "MS_ARMS", "MS_NCAL", "TH_BS")


def split_suffix():
    """Round 5: jobs of one (direction, data, seed) split by env knobs must not share a result basename (gates_r5 keeps
    the newest file per basename, B5). Empty when no split knob is set, so earlier tags are unchanged."""
    import os
    kv = [(k, os.environ[k]) for k in SPLIT_ENV if os.environ.get(k)]
    return "".join("_" + k + re.sub(r"[^A-Za-z0-9.]+", "-", v) for k, v in kv)


def load_all(families=None):
    """Import dirs_<family>.py (each registers its directions with @D): all of them, or only the given family letters,
    so a job never depends on modules of other families (a broken new family cannot break running waves)."""
    import importlib, glob, os
    for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dirs_*.py"))):
        fam = os.path.basename(f)[5:-3]
        if families is None or fam.upper() in families:
            importlib.import_module(f"{__package__}.{os.path.basename(f)[:-3]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--dir", required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--ntest", type=int, default=2000)
    ap.add_argument("--nitems", type=int, default=0); ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    load_all(None if a.list else {re.match(r"[A-Za-z]+", d).group(0).upper() for d in a.dir.split(",")})
    if a.list:
        for k in sorted(REG): print(k, REG[k][0])
        return
    C = Ctx(a.data, a.seed, a.ntest, a.nitems)
    for did in a.dir.split(","):
        C.tag = f"dir_{did}_{a.data.split(':')[0]}_s{a.seed}" + (f"_n{a.nitems}" if a.nitems else "")
        C.tag += split_suffix()
        C.rows, C.arrs = [], {}
        title, f = REG[did]; log("DIRECTION", did, title); t = time.time()
        f(C)
        log("DONE", did, f"{(time.time() - t) / 60:.1f} min")


if __name__ == "__main__":
    # under -m this file runs as __main__ while dirs_* register into the imported copy: delegate to that copy
    import importlib
    importlib.import_module(__spec__.name).main()
