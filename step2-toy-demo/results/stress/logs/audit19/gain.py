"""Why is the high-gain limit lower? (a) spike counts vs gain, (b) does putting back the training-size programming error help, (c) same error without the clip at 0."""
import json,sys,os
from pathlib import Path
sys.dont_write_bytecode=True
os.chdir('/data/chaoyihe/dm_snn/repo/step2-toy-demo'); sys.path.insert(0,'.')
import torch; torch.set_num_threads(1)
from experiments.beam_eval import eval_sets, load_model
from experiments.circuit_int4 import evaluate_chip
from experiments.convert_lab import get_device, load_env
from toy_demo.circuit_int4 import Errors, Int4CircuitLM
base=dict(sigma_g=0.02,prog='abs',read_noise=0.01,write_err=0.02,read_err=0.02,eps_hold=0.999,offset=0.02,thr_sigma=0.02,side=True)
E=lambda **k: Errors(**{**base,**k})
dev=get_device(); _,sl,demo,tokens=load_env(); T='results/stress/train/'
OUT=Path(__file__).with_name('gain.json'); res=json.loads(OUT.read_text()) if OUT.exists() else {}
PTS={'g1.00 p2':E(),'g1.07 p2':E(gain=1.07),'g1.07 p0':E(gain=1.07,sigma_g=0.0),'g1.07 p4':E(gain=1.07,sigma_g=0.04),'g1.07 p5':E(gain=1.07,sigma_g=0.05),'g1.00 p4':E(sigma_g=0.04)}
def spikes(ck,n=256):
    tk=tokens[:n].to(dev); st=ck.init_state(n); tot={}
    mask=(tk!=0) if False else None
    for t in range(tk.shape[1]-1):
        _,st,recs=ck.step(tk[:,t],st,record=True)
        for i,r in enumerate(recs):
            for k in ('q','k','v','o_spk','y_attn','g','u','p','y_ffn','h_out'):
                kk=f'{k}'; tot[kk]=tot.get(kk,0)+(r[k]!=0).float().mean().item(); tot[kk+'_mag']=tot.get(kk+'_mag',0)+r[k].abs().mean().item()
    L=(tk.shape[1]-1)*len(recs)
    return {k:v/L for k,v in tot.items()}
for M,s in (('BR8W',1),('TC4W',1),('BR8W',0)):
  for inj in ('abs2','abs4'):
    run=f'{M}_s{s}_{inj}_x4_b64'; m,cfg,_=load_model(Path(T+run)/'model.pt',sl,dev); p=torch.load(Path(T+run)/'int4.pt',map_location='cpu'); sets=eval_sets(sl,cfg)
    for k,e in PTS.items():
        key=f'{M}_s{s}_{inj}|{k}'
        if key in res: continue
        ch=[evaluate_chip(Int4CircuitLM(m,p,e,100+i),sl,cfg,demo,sets,tokens) for i in range(4)]
        r=dict(acc=sum(c['token_acc'] for c in ch)/4,recall=sum(c['recall'] for c in ch)/4)
        if k in ('g1.00 p2','g1.07 p2'): r['spk']=spikes(Int4CircuitLM(m,p,e,100))
        res[key]=r; OUT.write_text(json.dumps(res,indent=1)); print(key,round(100*r['acc'],3),round(100*(1-r['recall']),3),flush=True)
