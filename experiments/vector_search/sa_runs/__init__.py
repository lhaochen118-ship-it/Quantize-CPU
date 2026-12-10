"""Selection-aware experiment runners. The jobs are BLAS-bound (not kaggle_ops.par based): give the job's BLAS the
threads that kaggle_ops.cpu_runner reserved for its JOB_PAR workers (threads = vCPU // (lanes * ipar), so * ipar).
Runs before numpy is imported (package __init__ executes first under `python -m`)."""
import os as _os
_p = int(_os.environ.get("JOB_PAR", "1") or 1)
if _p > 1:
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if _os.environ.get(_v):
            _os.environ[_v] = str(int(_os.environ[_v]) * _p)
