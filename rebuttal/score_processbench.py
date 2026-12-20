'Score every step of every ProcessBench trace with a frozen process reward model (one forward pass per trace, causal prefix).'
import os,sys,json,time,argparse
os.environ.setdefault('HF_MODULES_CACHE','/tmp/prm-modules')
from pathlib import Path
import numpy as np,torch
from transformers import AutoModel,AutoTokenizer,AutoModelForCausalLM
ROOT=Path(__file__).resolve().parents[1]
SUBSETS=['gsm8k','math','olympiadbench','omnimath']
ap=argparse.ArgumentParser();ap.add_argument('--model',choices=['qwen','ms'],required=True);args=ap.parse_args()
out=ROOT/'rebuttal/scores';out.mkdir(parents=True,exist_ok=True)
if args.model=='qwen':
    path=ROOT/'models/qwen-prm-7b';tok=AutoTokenizer.from_pretrained(path,trust_remote_code=True)
    model=AutoModel.from_pretrained(path,trust_remote_code=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    sep=tok.encode('<extra_0>',add_special_tokens=False)[0];MAXLEN=4096
    def encode(ex):
        msgs=[{'role':'system','content':'Please reason step by step, and put your final answer within \\boxed{}.'},{'role':'user','content':ex['problem']},{'role':'assistant','content':'<extra_0>'.join(ex['steps'])+'<extra_0>'}]
        ids=tok.encode(tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=False),add_special_tokens=True)
        return ids,[i for i,v in enumerate(ids) if v==sep]
    def score(ids,pos):
        lg=model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False)[0][0][pos].float()
        return (lg[:,0]-lg[:,1]).cpu().numpy()   # error logit minus correct logit
else:
    path=ROOT/'models/ms-prm-7b';tok=AutoTokenizer.from_pretrained(path)
    model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    good,bad=tok.encode('+ -')[1:];tag=tok.encode('ки')[-1];MAXLEN=16384
    def encode(ex):
        body=' '.join(f"Step {i+1}: {s.replace('ки','')} ки\n" for i,s in enumerate(ex['steps']))
        ids=tok.encode(f"{ex['problem']} {body}")
        return ids,[i for i,v in enumerate(ids) if v==tag]
    def score(ids,pos):
        lg=model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False).logits[0][pos].float()
        return (lg[:,bad]-lg[:,good]).cpu().numpy()
meta={'model':args.model,'excluded':[],'seconds':{}}
with torch.inference_mode():
    for sub in SUBSETS:
        data=json.loads((ROOT/f'data/ProcessBench/{sub}.json').read_text());rows=[];t0=time.time()
        for gi,ex in enumerate(data):
            ids,pos=encode(ex)
            if len(pos)!=len(ex['steps']) or len(ids)>MAXLEN:
                meta['excluded'].append({'subset':sub,'group':gi,'tokens':len(ids),'tags':len(pos),'steps':len(ex['steps'])});continue
            s=score(ids,pos)
            for t,v in enumerate(s): rows.append((v,gi,t,ex['label']))
            if gi%200==0: print(sub,gi,len(data),f'{time.time()-t0:.0f}s',flush=True)
        a=np.array(rows);np.savez_compressed(out/f'{args.model}_{sub}.npz',raw=a[:,0],group=a[:,1].astype(int),step_idx=a[:,2].astype(int),first_error=a[:,3].astype(int))
        meta['seconds'][sub]=time.time()-t0
(out/f'{args.model}_meta.json').write_text(json.dumps(meta,indent=1));print('done',json.dumps({k:v for k,v in meta.items() if k!='excluded'}),'excluded',len(meta['excluded']))
