"""dirs_aa.JP with default switches reproduces dirs_w.joint_plus (same clip-quantile sample, rseed=1): identical
choices, bits and recalls. Run: python3 -m experiments.vector_search.sa_runs.tests.test_aa"""
import numpy as np
from experiments.vector_search.sa_runs.directions import Ctx
from experiments.vector_search.sa_runs.dirs_w import joint_plus, calib_top
from experiments.vector_search.sa_runs.dirs_aa import JP, pad8


def main():
    C = Ctx("synth:d=40,n=12000", 0); C.tag = "test_aa"; cal = calib_top(C)
    for T in (40, 80):
        W = joint_plus(C, T, cal, log=False)
        jp = JP(C, T, cal, rseed=1); sel = jp.select(); a = jp.arm(sel["final"], "joint+")
        assert (W["clip"], W["lam"], W["fk"]) == (sel["final"][1] if sel["final"][0] == "T" else sel["clip"][1], sel["final"][2] if sel["final"][0] == "T" else sel["nofac"][2], sel["fk"]), (W["clip"], W["lam"], W["fk"], sel)
        assert abs(W["final"][0]["r10"] - a["m"]["r10"]) < 1e-9 and abs(W["final"][0]["r10_val"] - a["m"]["r10_val"]) < 1e-9
        assert a["bits"] == W["bits_total"] == T
        k = jp.arm(sel["kval"], "k"); assert W["kappa_val"] == sel["kval"][1][1] and abs(W["joint_kval"][0]["r10"] - k["m"]["r10"]) < 1e-9
    assert pad8(200) == 0 and pad8(50) == 6
    print("test_aa OK")


if __name__ == "__main__":
    main()
