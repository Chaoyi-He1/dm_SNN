"""Independent re-measurement. Errors written out by hand; does not import stress4.AXES."""
import json,sys,time,os
from pathlib import Path
sys.dont_write_bytecode=True
os.chdir('/data/chaoyihe/dm_snn/repo/step2-toy-demo'); sys.path.insert(0,'.')
import torch
torch.set_num_threads(1)
from experiments.beam_eval import eval_sets, load_model
from experiments.circuit_int4 import evaluate_chip
from experiments.convert_lab import get_device, load_env
from toy_demo.circuit_int4 import Errors, Int4CircuitLM
OUT=Path(__file__).with_name('remeasure.json')
base=dict(sigma_g=0.02,prog='abs',read_noise=0.01,write_err=0.02,read_err=0.02,eps_hold=0.999,offset=0.02,thr_sigma=0.02,side=True)
E=lambda **k: Errors(**{**base,**k})
R1=E(prog='rram_1d',sigma_g=1.0)
T='results/stress/train/'
A=[('TC4W',s,'abs4','rram1d=1.0',R1,100,10) for s in (0,1,2)]
A+=[('BR8W',1,'abs4','rram1d=1.0',R1,100,10),('BR8W',2,'abs4','prog=0.07',E(sigma_g=0.07),100,10),
    ('TC4W',0,'abs3','prog=0.07',E(sigma_g=0.07),100,10),('TC4W',1,'abs4','gain_hi=1.07',E(gain=1.07),100,10),
    ('TC4W',1,'abs2','rram1d=1.0',R1,100,10),
    ('TC4W',1,'abs4.pairs2','prog=0.1',E(sigma_g=0.10,pairs=2),100,10)]
A+=[('TC4W',s,'abs4','rram1d=1.0',R1,940,20) for s in (0,1,2)]
A+=[('BR8W',s,'abs4','rram1d=1.0',R1,940,20) for s in (0,1,2)]
dev=get_device(); _,sl,demo,tokens=load_env()
res=json.loads(OUT.read_text()) if OUT.exists() else {}
cache={}
def get(run):
    if run not in cache:
        cache.clear()
        m,cfg,info=load_model(Path(T+run)/'model.pt',sl,dev)
        cache[run]=(m,cfg,torch.load(Path(T+run)/'int4.pt',map_location='cpu'),eval_sets(sl,cfg))
    return cache[run]
def ev(run,e,seed):
    m,cfg,p,sets=get(run)
    return evaluate_chip(Int4CircuitLM(m,p,e,seed),sl,cfg,demo,sets,tokens)
for M,s,inj,name,e,c0,n in A:
    key=f'{M}_s{s}_{inj}|{name}|{c0}'
    if key in res: continue
    t=time.time(); run=f'{M}_s{s}_{inj.split(".")[0]}_x4_b64'
    for r in (run,f'{M}_s{s}_int4'):
        if 'ideal|'+r not in res: res['ideal|'+r]=ev(r,Errors(),0)
    ch=[ev(run,e,c0+i) for i in range(n)]
    ref=res[f'ideal|{M}_s{s}_int4']
    da=100*(ref['token_acc']-sum(c['token_acc'] for c in ch)/n); dr=100*(ref['recall']-sum(c['recall'] for c in ch)/n)
    res[key]=dict(chips=ch,acc_drop=da,recall_drop=dr,sec=time.time()-t)
    OUT.write_text(json.dumps(res,indent=1))
    msg=f'{key}: {da:.3f}/{dr:.3f} {"PASS" if da<=.5 and dr<=2 else "FAIL"}'
    d='eval' if c0==100 else None
    if d:
        nm=f'{M}_s{s}_'+(inj.replace('abs4','abs4x4').replace('abs3','abs3x4').replace('abs2','abs2x4'))
        st=json.load(open(f'results/stress/{d}/{nm}.json')); sc=st['rows'][name]['chips']
        same=[all(a[k]==b[k] for k in ('token_acc','recall','demo')) for a,b in zip(ch,sc)]
        md=max(abs(a['token_acc']-b['token_acc']) for a,b in zip(ch,sc)),max(abs(a['recall']-b['recall']) for a,b in zip(ch,sc))
        msg+=f' | identical {sum(same)}/{len(sc)} maxdiff acc {md[0]:.2e} recall {md[1]:.2e}; stored {st["rows"][name]["summary"]["ref_acc_drop_pt"]:.3f}/{st["rows"][name]["summary"]["ref_recall_drop_pt"]:.3f}; ideal same {st["ideal"]["token_acc"]==res["ideal|"+run]["token_acc"]} {st["ref_ideal"]["recall"]==ref["recall"]}'
    print(msg,round(time.time()-t,1),'s',flush=True)
