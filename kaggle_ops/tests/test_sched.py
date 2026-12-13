#!/usr/bin/env python3
"""Tests of the multi-account scheduler (no Kaggle calls). Run: python3 kaggle_ops/tests/test_sched.py
Ported from HMM-Develop research/sched/test_sched.py; the HMM job registry is replaced by a synthetic generic job set."""
import os, sys, json, tempfile, collections, random, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from kaggle_ops.costs import CostModel, load_jobs, job_key
from kaggle_ops.plan import plan, naive, plan_gpu, SESSION, plan_mixed, L4VM, Infeasible, attach_after
from kaggle_ops import orchestrate as O
from kaggle_ops.accounts import cpu_priority, CFG


def synthetic_jobs(n=60, seed=0):
    """A wave shaped like a real one: many short jobs, some medium, a few long parallel-friendly ones."""
    r = random.Random(seed); jobs = []
    for i in range(n):
        u = r.random()
        est = r.uniform(2, 8) if u < 0.6 else (r.uniform(15, 40) if u < 0.9 else r.uniform(90, 200))
        jobs.append({"cmd": f"python3 -m pkg.exp.run cfg{i} --seed {i % 3}", "key": f"run cfg{i}", "sources": "u/data",
                     "pin": None, "est_min": round(est, 1), "mem_gb": round(r.uniform(1, 6), 1),
                     "par_fraction": 0.9 if est > 60 else 0.0})
    return jobs


def test_costs(tmp):
    obs = os.path.join(tmp, "observed.jsonl")
    with open(obs, "w") as f:      # a parallel run (ipar 4, f 0.9) of 10 min wall = 10 / 0.325 = ~30.8 serial minutes (A57)
        f.write(json.dumps({"cmd": "python3 -m a.b x", "key": "k1", "rc": 0, "wall_min": 10.0, "ipar": 4,
                            "par_fraction": 0.9, "peak_rss_gb": 5.0}) + "\n")
    cm = CostModel(obs)
    j = {"cmd": "python3 -m a.b x", "key": "k1", "par_fraction": 0.9}
    assert abs(cm.minutes(j) - 10.0 / 0.325) < 1e-6, cm.minutes(j)
    assert abs(cm.minutes(j, 4) - 10.0) < 1e-6
    assert abs(cm.mem_gb(j) - 5.0 / 2.5) < 1e-6                     # peak of 4 workers -> base memory
    assert cm.minutes({"cmd": "python3 -m z", "est_min": 7}) == 7.0  # prior when nothing observed
    assert job_key({"cmd": "python3 -m a.b x"}) == "python3 -m" and job_key({"cmd": "m a b"}) == "m a"
    p = os.path.join(tmp, "jobs.txt"); open(p, "w").write("# comment\nm a 1\n{\"cmd\": \"m b 2\", \"est_min\": 3}\n")
    js = load_jobs(p, "u/src"); assert [x["cmd"] for x in js] == ["m a 1", "m b 2"] and js[0]["sources"] == "u/src"


def test_plan(cm, jobs):
    p = plan(jobs, cm); nv = naive(jobs, cm)
    cmds = collections.Counter(j["cmd"] for s in p["sessions"] for j in s["jobs"])
    assert sorted(cmds) == sorted(j["cmd"] for j in jobs) and max(cmds.values()) == 1, "every job exactly once"
    use = SESSION["mem_gb"] - SESSION["reserve_gb"]
    for s in p["sessions"]:
        assert s["lanes"] * max(j["ipar"] for j in s["jobs"]) <= SESSION["vcpu"], s
        assert s["est_min"] <= SESSION["max_min"]
        conc = sorted((cm.mem_gb(j, j["ipar"]) for j in s["jobs"]), reverse=True)[:s["lanes"]]
        assert sum(conc) <= use + 1e-6, (s["lanes"], conc)
    assert p["makespan_min"] < nv["makespan_min"], (p["makespan_min"], nv["makespan_min"])
    return p, nv


def test_gpu():
    tasks = [{"name": "a", "l4_min": 12, "datasets": {"ds-a": 22}},
             {"name": "b", "l4_min": 30, "datasets": {"ds-b": 178}},
             {"name": "c", "l4_min": 20, "datasets": {"ds-c": 47.6}},
             {"name": "a2", "t4_min": 60, "datasets": {"ds-a": 22}}]        # legacy estimate: converted, never run on T4
    g = plan_gpu(tasks, accounts=cpu_priority()[:4])
    names = [n for s in g["sessions"] for n in s["tasks"]]
    assert sorted(names) == sorted(t["name"] for t in tasks)
    for s in g["sessions"]:                     # dataset affinity: both ds-a tasks in the same session
        if "a" in s["tasks"]: assert "a2" in s["tasks"]
    assert len({s["account"] for s in g["sessions"]}) == len(g["sessions"])
    return g


def test_orchestrator(p):
    d = tempfile.mkdtemp(); pp = os.path.join(d, "plan.json"); json.dump(p, open(pp, "w"))
    fail = {"qa-cpu-t-000", "qa-cpu-t-005"}
    b = O.FakeBackend(scale=0.002, fail=fail, seed=1)
    st = O.run(pp, d, "t", b, tick=0.001, max_ticks=40, prefix="qa")          # interrupted mid-wave ("restart")
    assert any(s["status"] in ("pushed", "running") for s in st["sessions"])
    b2 = O.FakeBackend(scale=0.002, fail=fail, seed=1); b2.t, b2.running, b2.est = b.t, b.running, getattr(b, "est", {})
    b2.kind = getattr(b, "kind", {})
    st = O.run(pp, d, "t", b2, tick=0.001, prefix="qa")                       # resume from the state file
    assert all(s["status"] == "collected" for s in st["sessions"]), collections.Counter(s["status"] for s in st["sessions"])
    pushes = collections.Counter(slug for (_, slug) in b2.t)
    assert max(pushes.values()) == 1, "nothing pushed twice"
    assert len(b2.t) == len(p["sessions"]) + len(fail), (len(b2.t), len(p["sessions"]))
    for s in st["sessions"]:
        if s["sid"] in (0, 5): assert s["attempts"] == 1 and s["slug"].endswith("-r1")
    return st


def test_parsimony_and_deps(p):
    """Plan uses a PREFIX of the priority list; the orchestrator fills higher-priority accounts first; sessions with
    "after" wait for their dependency."""
    acc = cpu_priority()
    granted = [a for a in CFG["cpu_priority"] if a in acc]          # config order first (accounts with a token)
    assert acc[:len(granted)] == granted, acc[:6]
    assert p["accounts_used"] == acc[:len(p["accounts_used"])], "accounts must be a prefix of the priority list"
    small = {"sessions": [{"sources": "x", "lanes": 4, "jobs": [{"cmd": f"m d{i} e", "ipar": 1, "est_min": 5}], "est_min": 8.0}
                          for i in range(7)], "accounts_used": acc[:2]}
    small["sessions"][0]["after"] = ["nhatlong1103/qa-gpu-extract-x"]
    d = tempfile.mkdtemp(); pp = os.path.join(d, "plan.json"); json.dump(small, open(pp, "w"))
    b = O.FakeBackend(scale=0.002, seed=2); b.dep_delay = 0.05
    st = O.run(pp, d, "p", b, tick=0.001)
    used = collections.Counter(s["acc"] for s in st["sessions"])
    first5 = [s["acc"] for s in sorted(st["sessions"], key=lambda s: s["t_push"])[:5]]
    assert set(used) <= set(acc[:2]) and first5 == [acc[0]] * 5, (used, first5)
    t_dep = st["sessions"][0]["t_push"]; t_first = min(s["t_push"] for s in st["sessions"])
    assert t_dep - t_first >= 0.04, "dependent session pushed before its GPU kernel completed"
    return used


def test_after_attach(jobs):
    js = [dict(j) for j in jobs[:5]]; js[2]["after"] = ["nhatlong1103/qa-gpu-x"]
    p = attach_after(plan(js, CostModel(None)), js)
    ses = [s for s in p["sessions"] if any(j["cmd"] == js[2]["cmd"] for j in s["jobs"])][0]
    assert ses["after"] == ["nhatlong1103/qa-gpu-x"]


def test_mixed_fill_first(cm, jobs):
    """D28/D29: heavy jobs on L4x4 VMs when faster; both pools filled account by account in priority order
    (2 L4 + 5 CPU sessions on account 1 before account 2 gets any)."""
    acc = cpu_priority()
    p = plan_mixed(jobs, cm, accounts=acc)
    got = collections.Counter(j["cmd"] for s in p["sessions"] for j in s["jobs"])
    assert sorted(got) == sorted(j["cmd"] for j in jobs) and max(got.values()) == 1, "every job exactly once"
    base = {"makespan_min": float("inf")}
    try:
        base = plan(jobs, cm, accounts=acc, eps=0.0)
        assert p["makespan_min"] <= base["makespan_min"] + 1e-6, (p["makespan_min"], base["makespan_min"])
    except Infeasible:
        assert p["n_l4_sessions"] > 0, "a CPU-infeasible job set must be split onto L4 VMs"
    for s in p["sessions"]:
        if s.get("kind") == "l4":
            assert s["lanes"] <= L4VM["max_lanes"] and s["lanes"] * s["jobs"][0]["ipar"] <= L4VM["vcpu"]
            assert s["account"] not in ("thanhnhan2007",), "no-rules account got an L4 session"
    ses = [dict(kind="l4", sources="x", lanes=1, jobs=[{"cmd": f"m l{i} e", "ipar": 15, "est_min": 5}], est_min=9.0) for i in range(5)] + \
          [dict(kind="cpu", sources="x", lanes=4, jobs=[{"cmd": f"m c{i} e", "ipar": 1, "est_min": 5}], est_min=8.0) for i in range(12)]
    small = {"sessions": ses, "accounts_used": acc}
    d = tempfile.mkdtemp(); pp = os.path.join(d, "plan.json"); json.dump(small, open(pp, "w"))
    b = O.FakeBackend(scale=0.002, seed=3); st = O.run(pp, d, "m", b, tick=0.001, prefix="qa")
    assert all(s["status"] == "collected" for s in st["sessions"])
    first = lambda k, n: [s["acc"] for s in sorted([s for s in st["sessions"] if s.get("kind", "cpu") == k], key=lambda s: s["t_push"])[:n]]
    assert first("l4", 4) == [acc[0]] * 2 + [acc[1]] * 2, first("l4", 4)
    assert first("cpu", 10) == [acc[0]] * 5 + [acc[1]] * 5, first("cpu", 10)
    assert all(s["slug"].startswith("qa-l4cpu-") for s in st["sessions"] if s.get("kind") == "l4")
    return p, base


def test_gpu_book_respected():
    """orchestrate 'l4' sessions (CPU work on an L4x4 VM) share the 2 GPU slots with gpu_dispatch: an account whose
    slots are held in $SP/gpu_slots.json gets no L4 VM session."""
    acc = cpu_priority(); d = tempfile.mkdtemp(); book = os.path.join(d, "gpu_slots.json")
    json.dump({"slots": {acc[0]: [{"ref": "x/a", "t": time.time()}, {"ref": "x/b", "t": time.time()}],
                         acc[1]: [{"ref": "x/c", "t": time.time() - 13 * 3600}]}}, open(book, "w"))      # acc[1]'s entry is stale
    ses = [dict(kind="l4", sources="x", lanes=1, jobs=[{"cmd": f"m g{i} e", "ipar": 15, "est_min": 5}], est_min=9.0) for i in range(3)]
    pp = os.path.join(d, "plan.json"); json.dump({"sessions": ses, "accounts_used": acc}, open(pp, "w"))
    st = O.run(pp, d, "g", O.FakeBackend(scale=0.002, seed=1), tick=0.001, prefix="qa", gpu_book=book)
    got = [s["acc"] for s in sorted(st["sessions"], key=lambda s: s["t_push"])]
    assert acc[0] not in got and got[:2] == [acc[1]] * 2, got


def test_external_full_account_retried():
    """An account whose 5 CPU slots are held by kernels OUTSIDE the wave ("Maximum batch CPU session count") is only
    paused (FULL_RETRY_S), not avoided for good: once it frees up, the wave uses it again."""
    acc = cpu_priority()[:2]; d = tempfile.mkdtemp()

    class Busy(O.FakeBackend):
        def push(self, a, slug, kdir):
            if a == acc[0] and time.time() < self.free_at:
                raise RuntimeError("Kernel push error: Maximum batch CPU session count of 5 reached.")
            super().push(a, slug, kdir)
    ses = [dict(sources="x", lanes=1, jobs=[{"cmd": f"m e{i} e", "ipar": 1, "est_min": 50}], est_min=50.0) for i in range(12)]
    pp = os.path.join(d, "plan.json"); json.dump({"sessions": ses, "accounts_used": acc}, open(pp, "w"))
    b = Busy(scale=0.002, seed=2); b.free_at = time.time() + 0.05
    st = O.run(pp, d, "x", b, accounts=acc, tick=0.001, prefix="qa")
    used = collections.Counter(s["acc"] for s in st["sessions"])
    assert all(s["status"] == "collected" for s in st["sessions"]) and used[acc[0]] > 0, used
    assert not any(s.get("avoid") for s in st["sessions"]), "a full account must not be avoided for good"


def test_result_gates():
    """Round-5 gates: sessions with "gate" wait for gates.json; "pass" releases them, "fail" drops them (never pushed)."""
    d = tempfile.mkdtemp(); acc = cpu_priority()[:1]
    ses = [dict(sources="x", lanes=1, jobs=[{"cmd": f"m g{i} e", "ipar": 1, "est_min": 5}], est_min=5.0,
                **({"gate": g} if g else {})) for i, g in enumerate([None, "G-A", "G-B", "G-A"])]
    pp = os.path.join(d, "plan.json"); json.dump({"sessions": ses, "accounts_used": acc}, open(pp, "w"))
    st = O.run(pp, d, "gt", O.FakeBackend(scale=0.002), accounts=acc, tick=0.001, prefix="qa", max_ticks=200)
    by = {s["sid"]: s["status"] for s in st["sessions"]}
    assert by[0] == "collected" and by[1] == by[2] == by[3] == "planned", by     # gates pending: nothing gated is pushed
    json.dump({"G-A": {"status": "pass"}, "G-B": {"status": "fail"}}, open(os.path.join(d, "gates.json"), "w"))
    st = O.run(pp, d, "gt", O.FakeBackend(scale=0.002), accounts=acc, tick=0.001, prefix="qa")
    by = {s["sid"]: s["status"] for s in st["sessions"]}
    assert by[1] == by[3] == "collected" and by[2] == "dropped" and "gate_fail:G-B" in st["sessions"][2]["note"], by


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t: test_costs(t)
    cm = CostModel(None); jobs = synthetic_jobs()
    p, nv = test_plan(cm, jobs)
    g = test_gpu()
    test_orchestrator(p)
    used = test_parsimony_and_deps(p)
    test_after_attach(jobs)
    pm, pb = test_mixed_fill_first(cm, jobs)
    test_gpu_book_respected()
    test_external_full_account_retried()
    test_result_gates()
    print(f"mixed plan: {pm['n_l4_sessions']} L4 + {pm['n_sessions'] - pm['n_l4_sessions']} CPU sessions, makespan "
          f"{pm['makespan_min']} min (CPU only {pb['makespan_min']} min)")
    print(f"SCHED TESTS PASSED | {len(jobs)} synthetic jobs: plan {p['n_sessions']} sessions {p['makespan_min']} min on "
          f"{len(p['accounts_used'])} accounts vs naive {nv['n_sessions']} sessions {nv['makespan_min']} min | "
          f"GPU plan {[(s['tasks'], s['account'], s['wall_min']) for s in g['sessions']]}")
