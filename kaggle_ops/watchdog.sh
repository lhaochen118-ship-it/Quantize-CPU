#!/bin/bash
# Keep the single orchestrator alive (lesson TONG_HOP C3: it died 3 times on container/worker restarts, once unnoticed for ~80 min).
# usage: SP=<scratchpad> setsid nohup bash kaggle_ops/watchdog.sh >/dev/null 2>&1 < /dev/null &   (run from the repo root)
# BEFORE editing the state by hand: pkill -f kaggle_ops/watchdog.sh FIRST (else it restarts the orchestrator mid-edit),
# then stop the orchestrator, edit, restart both.
# Every 120 s: if no orchestrator process exists, restart it (it resumes from its state file). Does NOT survive a container
# restart itself: after any restart notice, also re-launch this watchdog and check `pgrep -af kaggle_ops`.
SP=${SP:?set SP}
while true; do
  if ! pgrep -f "python3 -m kaggle_ops.orchestrate" >/dev/null; then
    echo "=== watchdog restart $(date)" >> "$SP/w1/orch.log"
    setsid nohup bash -c "KAGGLE_OPS_OBSERVED=$SP/w1/observed.jsonl python3 -m kaggle_ops.orchestrate $SP/w1/plan_real.json $SP/w1/orch --wave w1r --kag $SP/kag.sh --prefix qsa --code kaggle_ops,experiments --scratch $SP/w1/k --max-polls-per-min 12 >> $SP/w1/orch.log 2>&1; echo ORCH_EXIT \$? >> $SP/w1/orch.log" >/dev/null 2>&1 < /dev/null &
  fi
  sleep 120
done
