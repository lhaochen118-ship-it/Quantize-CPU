#!/usr/bin/env python3
"""Tests of kaggle_ops/publish_dataset.py with a fake Kaggle backend (no network). Run: python3 kaggle_ops/tests/test_publish_dataset.py"""
import os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from kaggle_ops import publish_dataset as P


class Fake:
    def __init__(self, busy=(), reply="Dataset creation successful"):
        self.busy = set(busy); self.calls = []; self.ds = {}; self.reply = reply

    def _k(self, acc, *a, timeout=600):
        self.calls.append((acc,) + a)
        if a[:2] == ("datasets", "status"):
            return "ready" if a[2] in self.ds else "404 Client Error: Not Found"
        if a[:2] in (("datasets", "create"), ("datasets", "version")):
            if acc in self.busy: return "429 Client Error: Too Many Requests"
            d = a[3]; assert "--public" in a or a[1] == "version"
            assert not any(os.path.islink(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs), "symlink staged"
            self.ds[f"{acc}/" + __import__("json").load(open(os.path.join(d, "dataset-metadata.json")))["id"].split("/")[1]] = \
                sorted(os.path.relpath(os.path.join(r, f), d) for r, _, fs in os.walk(d) for f in fs if f != "dataset-metadata.json")
            return self.reply
        if a[:2] == ("datasets", "files"):
            return "name,size,creationDate\n" + "".join(f"{f},1,x\n" for f in self.ds[a[2]])
        return ""


def main():
    with tempfile.TemporaryDirectory() as t:
        P.CATALOG = os.path.join(t, "DATASETS.md")
        src = os.path.join(t, "res"); os.makedirs(os.path.join(src, "sub"))
        open(os.path.join(src, "a.npy"), "w").write("1"); open(os.path.join(src, "sub", "b.json"), "w").write("{}")
        os.symlink(os.path.join(src, "a.npy"), os.path.join(src, "link.npy"))
        f = Fake(busy={"nhatlong1103"}); logs = []
        r = P.publish(src, "qa-results-w1", "QA results wave 1", f, owners=["nhatlong1103", "yuan1103"], sleep=lambda s: None,
                      log=logs.append)
        assert r["owner"] == "yuan1103" and r["ref"] == "yuan1103/qa-results-w1" and r["files"] == 3, r   # busy -> 2nd owner
        assert "yuan1103/qa-results-w1" in open(P.CATALOG).read()
        r2 = P.publish(src, "qa-results-w1b", "QA results wave 1", Fake(), owners=["nhatlong1103"], sleep=lambda s: None, log=logs.append)
        assert r2["reused"] and r2["ref"] == "yuan1103/qa-results-w1", r2                                  # same content: no upload
        e, w = P.check(src, "ab", "x"); assert len(e) == 2, e
        open(os.path.join(src, "d.txt"), "w").write("other")          # 10/12: CLI printed only a progress bar, but it landed
        f3 = Fake(reply="100%|##########| 1.43G/1.43G [00:10<00:00, 144MB/s]")
        r3 = P.publish(src, "qa-results-w3", "QA results wave 3", f3, owners=["nhatlong1103", "yuan1103"], sleep=lambda s: None,
                       log=logs.append)
        assert r3["owner"] == "nhatlong1103" and list(f3.ds) == ["nhatlong1103/qa-results-w3"], (r3, f3.ds)   # no duplicate
        try:
            P.publish(src, "qa-x-new", "QA results wave 9", Fake(busy={"nhatlong1103", "yuan1103"}), owners=["nhatlong1103", "yuan1103"],
                      sleep=lambda s: None, log=logs.append) if open(os.path.join(src, "c.txt"), "w").write("new") else None
            raise AssertionError("both owners busy must raise")
        except RuntimeError as ex:
            assert "no dataset owner" in str(ex)
    print("PUBLISH DATASET TESTS PASSED")


if __name__ == "__main__":
    main()
