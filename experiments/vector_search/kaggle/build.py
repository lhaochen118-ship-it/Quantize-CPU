import json, sys, re
core = open("/home/user/qvs/qvs/core.py").read()
meth = open("/home/user/qvs/qvs/methods.py").read().replace("from .core import random_orthogonal, eig_desc, allocate_bits, Encoder", "")
tail = open("/home/user/kk/e2/runner_tail.py").read()
def make(cfg, path):
    open(path, "w").write(core + "\n" + meth + "\n" + tail.replace("__CFG__", json.dumps(cfg)))
if __name__ == "__main__":
    make(json.loads(sys.argv[1]), sys.argv[2])
