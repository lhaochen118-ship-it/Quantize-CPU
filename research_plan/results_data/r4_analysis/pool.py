import numpy as np,glob,re
from load import *
F={}
for f in glob.glob('/tmp/claude-0/s/186534442298/scratchpad/w1/k/**/dir_AA20_*.npz',recursive=True):
    m=re.search(r'dir_AA20_(\w+?)_s(\d)(_n(\d+))?\.npz',f); data,s,n=m.group(1),int(m.group(2)),m.group(4)
    if n=='50000': continue
    F[(data,s)]=np.load(f)
rng=np.random.default_rng(12345)
for data in ['t2i','msm','hpq','deep','dbp']:
  for B in (1,2):
    seeds=sorted(s for (d,s) in F if d==data)
    J=[];Bb=[];A=[];O=[];J1=[];JK=[]
    for s in seeds:
        z=F[(data,s)]
        J.append(z[f'B{B}_joint+_rt']/10); Bb.append(z[f'B{B}_'+[r for r in rows('AA20',data,s) if r.get('summary')=='final' and r['B']==B][0]['best_baseline']+'_rt']/10)
        A.append(z[f'B{B}_avq_pq_rt']/10); O.append(z[f'B{B}_opq_rt']/10); JK.append(z[f'B{B}_joint_(kappa_on_Q_val)_rt']/10)
        # check vs json
        fr=[r for r in rows('AA20',data,s) if r.get('summary')=='final' and r['B']==B][0]
        assert abs(J[-1].mean()-fr['joint_plus_r10'])<1e-6 and abs(Bb[-1].mean()-fr['best_r10'])<1e-6,(data,s,B)
    J,Bb,A,O,JK=map(np.array,(J,Bb,A,O,JK))
    def pooled(a,b):
        d=(a-b).mean(0) # per query, seed-averaged
        S=a.shape[0]; nq=d.size
        bs=[]
        for _ in range(2000):
            qi=rng.integers(0,nq,nq); si=rng.integers(0,S,S)
            bs.append((a[si][:,qi]-b[si][:,qi]).mean())
        bsq=[d[rng.integers(0,nq,nq)].mean() for _ in range(2000)]
        per=(a-b).mean(1)
        return d.mean(), np.percentile(bsq,[2.5,97.5]), np.percentile(bs,[2.5,97.5]), per
    out=[]
    for nm,b in (('best',Bb),('avq',A),('opq',O),('jk',JK)):
        m,ciq,cis,per=pooled(J,b)
        out.append(f"{nm}: {m:+.4f} q[{ciq[0]:+.4f},{ciq[1]:+.4f}] qs[{cis[0]:+.4f},{cis[1]:+.4f}] per-seed {' '.join(f'{x:+.4f}' for x in per)} sd {per.std(ddof=1):.4f} flips {int((np.sign(per)!=np.sign(m)).sum())}")
    print(f"{data} B{B} S={len(seeds)} joint+ {J.mean():.4f} (sd {J.mean(1).std(ddof=1):.4f}) best {Bb.mean():.4f} avq {A.mean():.4f} opq {O.mean():.4f} jk {JK.mean():.4f}")
    for o in out: print('   ',o)
