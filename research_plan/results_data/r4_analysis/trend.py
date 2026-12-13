from load import *
import sys
did=sys.argv[1]
for data in ['t2i','msm','hpq','deep','dbp']:
  for r in rows(did,data):
    if r.get('summary')=='point':
      print(data,'P',{k:r.get(k) for k in ('B','shift','t','lam','point','variant','gamma','log_kind','problem','level','d_syn','nu') if r.get(k) is not None},'delta=%.4f'%r['delta'] if r.get('delta') is not None else '', 'dval=%s'%r.get('delta_val'),'r10a=%s r10b=%s'%(r.get('r10_a'),r.get('r10_b')),'trsym=%s'%(round(r['m_tr_sym'],3) if r.get('m_tr_sym') is not None else None))
    elif r.get('summary') in ('trend','lopo','lodo','val_sign_rule','table','mean_share','selector','drift','AB17','AB07 d vs 2d','AB08 d vs PCA-cut','AB09 raw vs normalised items','norms','pca_cut','skipped'):
      print(data,r['summary'],{k:v for k,v in r.items() if not k.startswith('_') and k not in ('tag','data','seed','n','d','summary') and v is not None and not k.startswith('m_')})
