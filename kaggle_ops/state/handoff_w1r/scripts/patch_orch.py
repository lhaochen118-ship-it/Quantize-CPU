p='/home/user/Quantize-CPU/kaggle_ops/orchestrate.py'; s=open(p).read()
def rep(a,b):
    global s
    assert a and s.count(a)==1, a[:60]; s=s.replace(a,b)
rep('''    polls = []; ticks = 0; deps = {}; dep_next = 0.0
    while True:''','''    polls = []; ticks = 0; deps = {}; dep_next = 0.0
    full_until = {}             # acc -> time: slots held by kernels outside this wave (smoke, other waves) -> retry later
    while True:''')
rep('''            cand = [a for a in cand if running[(a, kind)] + book.get(a, 0) < SLOTS_BY_KIND[kind]]   # fill-first below''',
'''            cand = [a for a in cand if running[(a, kind)] + book.get(a, 0) < SLOTS_BY_KIND[kind]   # fill-first below
                    and full_until.get((a, kind), 0) <= now]''')
rep('''            except Exception as e:
                print(f"[orch] push failed {a}/{slug}: {str(e)[:200]}", flush=True); s.setdefault("avoid", []).append(a)''',
'''            except Exception as e:
                print(f"[orch] push failed {a}/{slug}: {str(e)[:200]}", flush=True)
                if "Maximum batch" in str(e):    # account full of kernels outside this wave: not a fault, retry it later
                    full_until[(a, kind)] = now + FULL_RETRY_S * backend_scale(backend)
                else:
                    s.setdefault("avoid", []).append(a)''')
rep('''TERMINAL = ("collected", "failed")''','''TERMINAL = ("collected", "failed")
FULL_RETRY_S = 300.0                          # "Maximum batch ... session count": re-try that account after 5 min''')
open(p,'w').write(s); print("patched")
