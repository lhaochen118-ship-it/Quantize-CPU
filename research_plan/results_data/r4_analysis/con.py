from load import *
import sys,statistics as st
def con(did,datas=('t2i','msm','hpq','deep','dbp'),filt=None,extra=()):
    for data in datas:
        g=collections.OrderedDict()
        for r in rows(did,data):
            if r.get('contrast') is None or r.get('mean_delta') is None: continue
            if filt and not filt(r): continue
            key=(r['contrast'],r.get('B'))+tuple(r.get(e) for e in extra)
            g.setdefault(key,[]).append(r)
        for key,rs in g.items():
            ds=[r['mean_delta'] for r in rs]; 
            v=''.join({'a>b':'+','a<b':'-','tie':'0'}.get(r.get('verdict'),'?') for r in sorted(rs,key=lambda r:r['_seed']))
            ba=rs[0].get('bits_total_a'); bb=rs[0].get('bits_total_b')
            neq=any(r.get('bits_total_a')!=r.get('bits_total_b') for r in rs)
            ra=st.mean(r.get('r10_a') or 0 for r in rs); rb=st.mean(r.get('r10_b') or 0 for r in rs)
            ci=f"[{rs[0]['ci_lo']:+.4f},{rs[0]['ci_hi']:+.4f}]" if len(rs)==1 else f"seeds {' '.join(f'{x:+.4f}' for x in ds)}"
            print(f"{data:5s} {key} a={ra:.4f} b={rb:.4f} d={st.mean(ds):+.4f} {ci} v={v} bits={ba}/{bb}{' UNEQ' if neq else ''}")
if __name__=='__main__':
    con(sys.argv[1], extra=tuple(sys.argv[2:]))
