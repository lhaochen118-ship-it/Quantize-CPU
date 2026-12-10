#!/bin/bash
# collect.sh <account> <slug>: pull a finished Kaggle CPU kernel built by kaggle_ops/cpu_runner and merge it (idempotent):
# per-job measurements -> kaggle_ops/state/observed.jsonl (cost model), optional project hook MERGE_CMD "<cmd>" called as
# `<cmd> <out_dir> <owner/slug>`, then .merged. Needs SP (scratchpad), REPO (repo path); BRANCH set -> commit + push
# observed.jsonl. Uses $SP/kag.sh (token wrapper; tokens never printed).
set -u
SP=${SP:?}; REPO=${REPO:?}; a=$1; s=$2; out=$SP/cpu/out_$s
[ -f $out/.merged ] && { echo "$s already merged"; exit 0; }
mkdir -p $out; KAG_TIMEOUT=900 $SP/kag.sh $a kernels output $a/$s -p $out >/dev/null 2>&1
cd $REPO && python3 - "$out" "$a/$s" <<'PY' || exit 1
import sys, json, os
from kaggle_ops import orchestrate as O
O.MERGE_CMD = os.environ.get("MERGE_CMD") or None
out, kid = sys.argv[1:3]
m = json.load(open(os.path.join(out, "cpu_manifest.json")))
print(kid, "rc", m.get("rc"), round(m.get("wall_min") or 0, 1), "min |", O.merge(out, kid, None), "job(s) ok")
PY
if [ -n "${BRANCH:-}" ]; then
  cd $REPO && git add kaggle_ops/state/observed.jsonl && git commit -q -m "Observed costs from $s" && \
    for i in 1 2 3 4; do git push -q origin $BRANCH && break; sleep $((2**i)); done
fi
