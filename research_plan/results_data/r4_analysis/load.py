import json,collections,math
D=json.load(open('/home/user/Quantize-CPU/research_plan/results_data/r4.json'))
R4=('AA','AB','AC','AD','AE')
def isfull(k):
    did,data,s=k.split('|')
    return data in ('t2i','msm','deep','hpq','dbp_n300000','dbp_n100000') and not (data=='dbp_n100000' and did not in ('AA02','AA06','AA09','AA14'))
def rows(did,data=None,seed=None,full=True):
    out=[]
    for k,v in D.items():
        d,dt,s=k.split('|')
        if d!=did: continue
        if full and not isfull(k): continue
        if data and not dt.startswith(data): continue
        if seed is not None and int(s)!=seed: continue
        for r in v: r=dict(r); r['_k']=k; r['_data']=dt.split('_')[0]; r['_seed']=int(s); out.append(r)
    return out
