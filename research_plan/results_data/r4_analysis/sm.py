from load import *
import sys
did=sys.argv[1]; cols=sys.argv[2].split(',') ; filt=sys.argv[3] if len(sys.argv)>3 else None
for d in ['t2i','msm','hpq','deep','dbp']:
    for r in rows(did,d,0):
        if filt and not eval(filt,{},{'r':r}): continue
        vals=[]
        for c in cols:
            v=r.get(c)
            if v is None: continue
            if isinstance(v,float): v=round(v,4)
            vals.append(f"{c}={v}")
        if vals: print(d[:4],' '.join(vals))
