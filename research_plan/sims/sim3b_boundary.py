"""Boundary-sigma law: recall under score-dependent noise v(s) ~= recall under homoscedastic noise with
sigma_eff = sqrt(v(tau)), tau = top-k threshold. Compare observed vs predicted for several v(s) families."""
import numpy as np, json
rng = np.random.default_rng(1); n, m, k = 200_000, 300, 10
def recall(s, sh):
    t = np.argpartition(-s, k)[:k]; e = np.argpartition(-sh, k)[:k]; return len(np.intersect1d(t, e)) / k
def rec(vfun):
    return np.mean([(lambda s: recall(s, s + np.sqrt(vfun(s)) * rng.standard_normal(n)))(rng.standard_normal(n)) for _ in range(m)])
tau = float(np.mean([np.sort(rng.standard_normal(n))[-k] for _ in range(50)]))
homo = {sg: rec(lambda s, sg=sg: np.full(n, sg ** 2)) for sg in [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6]}
sgs = np.array(list(homo)); rh = np.array(list(homo.values()))
interp = lambda se: float(np.interp(-se, -sgs[::-1], rh[::-1])) if False else float(np.interp(se, sgs, rh))
out = []
for sig in [0.05, 0.15]:
    for c in [-1.0, -0.5, 0.0, 0.5, 1.0]:
        Z = np.exp(c ** 2 / 2)  # E[exp(c s)] for s~N(0,1)
        vf = lambda s, c=c, Z=Z, sig=sig: sig ** 2 * np.exp(c * s) / Z
        obs = rec(vf); se = float(np.sqrt(vf(tau)))
        out.append(dict(sig=sig, c=c, sigma_boundary=round(se, 4), mean_mse=sig**2, recall_obs=round(obs, 3),
                        pred_from_boundary=round(interp(se), 3), pred_from_mse=round(interp(sig), 3)))
        print(json.dumps(out[-1]))
print("tau=%.3f homo curve:" % tau, {float(a): round(b, 3) for a, b in homo.items()})
json.dump(out, open("sim3b.json", "w"), indent=1)
