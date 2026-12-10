"""T3 redo: recall@10 among n items with s~N(0,1) (per query), additive noise e_j ~ N(0, v_j), E[v]=sig^2 fixed.
Compare homoscedastic vs heteroscedastic v (independent of s), and v correlated with s (selection-biased)."""
import numpy as np
rng = np.random.default_rng(0); n, m, k = 200_000, 200, 10
def recall(s, sh):
    t = np.argpartition(-s, k)[:k]; e = np.argpartition(-sh, k)[:k]; return len(np.intersect1d(t, e)) / k
for sig in [0.05, 0.15, 0.4]:
    out = {}
    for name in ["homo", "hetero_ln0.5", "hetero_ln1.0", "v_up_with_s", "v_down_with_s"]:
        rs = []
        for q in range(m):
            s = rng.standard_normal(n)
            if name == "homo": v = np.full(n, sig**2)
            elif name.startswith("hetero"):
                sd = float(name.split("ln")[1]); v = rng.lognormal(0, sd, n); v *= sig**2 / v.mean()
            elif name == "v_up_with_s": v = np.exp(0.5 * s); v *= sig**2 / v.mean()   # tail items noisier (clipping-like)
            else: v = np.exp(-0.5 * s); v *= sig**2 / v.mean()
            rs.append(recall(s, s + np.sqrt(v) * rng.standard_normal(n)))
        out[name] = np.mean(rs)
    print("sigma=%.2f " % sig + "  ".join("%s=%.3f" % kv for kv in out.items()))
