"""Kaggle account policy, read from kaggle_ops/config.json (names only; tokens are in $SP/secrets/accounts.tsv).
- CPU sessions: every granted account (a token in accounts.tsv), user priority first, then the rest in TSV order.
- GPU: RTX PRO 6000 / L4 x4 on every granted account except config["t4_only"] and config["gpu_excluded"];
  T4 x2 ONLY on config["t4_only"] (yeshenhi, mxuanquy), for jobs marked t4_ok.
Lessons: HMM-Develop research/sched/accounts.py, DECISIONS D16 / D29 / D48."""
import os, json

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.environ.get("KAGGLE_OPS_CONFIG") or os.path.join(HERE, "config.json")))
PRIORITY = list(CFG.get("cpu_priority", []))
EXCLUDED = set(CFG.get("excluded", []))          # user: never use these accounts (any kind of session)
GPU_EXCLUDED = set(CFG.get("gpu_excluded", []))
T4_ONLY = set(CFG.get("t4_only", []))
DATASET_OWNERS = list(CFG.get("dataset_owners", []))
NO_RULES = {k: set(v) for k, v in CFG.get("no_rules", {}).items()}
CPU_SLOTS = int(CFG.get("cpu_slots", 5))
GPU_SLOTS = int(CFG.get("gpu_slots", 2))


def granted(tsv=None):
    """Accounts with a token (names only; the token column is never read here)."""
    tsv = tsv or os.path.join(os.environ.get("SP", ""), "secrets", "accounts.tsv")
    if os.path.exists(tsv):
        return [a for a in (l.split("\t", 1)[0].strip() for l in open(tsv) if l.strip() and not l.startswith("#"))
                if a not in EXCLUDED]
    return [a for a in PRIORITY if a not in EXCLUDED]


def cpu_priority(tsv=None):
    g = granted(tsv)
    return [a for a in PRIORITY if a in g] + [a for a in g if a not in PRIORITY]


def gpu_accounts(tsv=None):
    """Every account that may get GPU work (big-GPU accounts and the T4-only ones), priority order."""
    return [a for a in cpu_priority(tsv) if a not in GPU_EXCLUDED]


def big_gpu_accounts(tsv=None):
    """Accounts that may get RTX / L4 sessions."""
    return [a for a in gpu_accounts(tsv) if a not in T4_ONLY]
