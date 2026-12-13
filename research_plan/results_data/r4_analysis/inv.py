from load import *
import sys
SKIP={'tag','data','seed','n','d','_k','_data','_seed'}
for did in sorted({k.split('|')[0] for k in D if k[:2] in R4}):
    rs=rows(did,seed=0)
    cols=collections.OrderedDict()
    for r in rs:
        for c,v in r.items():
            if c in SKIP: continue
            cols.setdefault(c,collections.Counter())
            if isinstance(v,str) or isinstance(v,bool): cols[c][str(v)]+=1
    print('=='+did, len(rs))
    s=[]
    for c,cnt in cols.items():
        if cnt and len(cnt)<=12: s.append(f"{c}:{{{','.join(list(cnt)[:12])}}}")
        elif cnt: s.append(f"{c}:<{len(cnt)} str>")
        else: s.append(c)
    print('  '+' | '.join(s))
