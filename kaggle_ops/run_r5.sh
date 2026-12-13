#!/bin/bash
# Round-5 orchestrator launcher + watchdog (research_plan/PIPELINE_R5.md). Run from the repo root with SP exported.
#   bash kaggle_ops/run_r5.sh start     -> start the orchestrator once (resumes from $SP/r5/orch/state_r5.json)
#   bash kaggle_ops/run_r5.sh watchdog  -> loop: every 120 s restart it if it is dead AND the state still has open sessions
# Gates: merge hook sa_runs/gates_r5.py rewrites $SP/r5/orch/gates.json after every collect.
SP=${SP:?set SP}; R=$SP/r5
start() {
  setsid nohup bash -c "KAGGLE_OPS_GATE=$R/.kaggle_gate KAGGLE_OPS_OBSERVED=$R/observed.jsonl python3 -m kaggle_ops.orchestrate $R/plan.json $R/orch --wave r5 --kag $SP/kag.sh --prefix qr5 --code kaggle_ops,experiments --scratch $R/k --max-polls-per-min 12 --merge-cmd 'python3 -m experiments.vector_search.sa_runs.gates_r5 --state $R/orch/state_r5.json --scan $R/k/cpu/out_*/jobs/*/out/dir_*.json' >> $R/orch.log 2>&1; echo ORCH_EXIT \$? >> $R/orch.log" >/dev/null 2>&1 < /dev/null &
}
open_sessions() {
  python3 -c "import json,sys; s=json.load(open('$R/orch/state_r5.json'))['sessions']; print(sum(x['status'] not in ('collected','failed','dropped') for x in s))" 2>/dev/null || echo 1
}
case "$1" in
  start) start ;;
  watchdog)
    while true; do
      if ! pgrep -f "kaggle_ops.orchestrate $R/plan.json" >/dev/null && [ "$(open_sessions)" != "0" ]; then
        echo "=== watchdog restart $(date -u)" >> $R/orch.log; start
      fi
      if ! pgrep -f "kaggle_ops.orchestrate $R/plan.json" >/dev/null && [ "$(open_sessions)" = "0" ]; then
        echo "=== watchdog exit: no open sessions $(date -u)" >> $R/orch.log; exit 0
      fi
      sleep 120
    done ;;
  *) echo "usage: run_r5.sh start|watchdog"; exit 2 ;;
esac
