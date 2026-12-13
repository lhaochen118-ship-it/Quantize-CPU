from load import *
import numpy as np,glob
for data in ['t2i','msm','hpq','deep','dbp']:
  for B in (1,2):
    for s in range(5):
      for r in rows('AA20',data,s):
        if r.get('summary')=='final' and r['B']==B:
          print(data,B,s,{k:r.get(k) for k in ['bits_total','joint_plus_r10','joint_plus_r10_val','avq_pq_r10','opq_r10','best_baseline','best_r10','delta','ci_lo','ci_hi','global_bits_item_joint_plus','global_bits_item_best','total_bits_gap_frac','skipped']})
