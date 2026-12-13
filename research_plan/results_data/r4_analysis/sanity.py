from load import *
import re
nan=collections.Counter(); oob=collections.Counter(); uneq=collections.Counter(); skip=collections.Counter(); ex={}
rec=re.compile(r'^(r10|r100|r1|r10_val|r10_a|r10_b|rr|rr_val|r10_rerank\d+|ndcg10|r10_test_seen|r10_test_unseen|r10_items|r10_ref|r10_avq|r10_joint_plus|act_t|act_v)$')
nkeys=collections.Counter()
for k,v in D.items():
    did=k.split('|')[0]
    if did[:2] not in R4: nkeys['other']+=1; continue
    nkeys['full' if isfull(k) else 'smoke']+=1
    if not isfull(k): continue
    for r in v:
        for c,x in r.items():
            if isinstance(x,float) and (math.isnan(x) or math.isinf(x)):
                nan[(did,c)]+=1
            if rec.match(c) and isinstance(x,(int,float)) and not isinstance(x,bool) and x is not None and not math.isnan(x) and (x<-1e-9 or x>1+1e-9):
                oob[(did,c)]+=1; ex[(did,c)]=x
        if r.get('bits_total_a') is not None and r.get('bits_total_b') is not None and r['bits_total_a']!=r['bits_total_b']:
            uneq[(did,r.get('contrast'))]+=1
        for c in r:
            if 'skip' in c.lower() and r[c] not in (None,0,False,'',[]): skip[(did,c,str(r[c])[:60])]+=1
print(nkeys)
print('NaN/inf:',dict(nan))
print('OOB:',{k:(v,ex[k]) for k,v in oob.items()})
print('UNEQ bits:',dict(uneq))
print('SKIP:'); [print(' ',k,v) for k,v in sorted(skip.items())]
