import torch,sys
sys.path.insert(0,'.')
torch.set_num_threads(4)
from toy_demo import weight_quant as wq
from snn_spec.circuit import program_pair
import statistics as st
def codes(run):
    p=torch.load(f'results/stress/train/{run}/int4.pt',map_location='cpu'); o={}
    for n,c in p.items():
        if 'packed' in c: o[n]=wq.unpack4(c['packed'],c['shape'],c['signed']).float()
    return o
g=torch.Generator().manual_seed(1)
for m in ('BR8W','TC4W'):
  for n in (2,3,4):
    row=[]
    for s in range(3):
      C=codes(f'{m}_s{s}_abs{n}_x4_b64')
      res={}
      for sig in (0.02,0.03,0.04):
        sl=[]
        for k,c in C.items():
            if '.weight' not in k or k.startswith(('emb','head')) or 'gates' in k: continue
            e=program_pair(c,7.0,sig,'abs',gen=g)
            sl.append(((e*c).sum()/(c*c).sum()).item())
        res[sig]=st.mean(sl)
      mc=st.mean([c.abs().mean().item() for k,c in C.items() if '.weight' in k and not k.startswith(('emb','head')) and 'gates' not in k])
      row.append((round(mc,2),{k:round(v,4) for k,v in res.items()}))
    print(m,'inj',n,row)
