'Local verifier: score each ProcessBench step from the problem and that step alone (no earlier steps), with the frozen Qwen2.5-Math-PRM-7B. Batched on GPU.'
import os,json,time
os.environ.setdefault('HF_MODULES_CACHE','/tmp/prm-modules')
from pathlib import Path
import numpy as np,torch
from transformers import AutoModel,AutoTokenizer
ROOT=Path(__file__).resolve().parents[1];path=ROOT/'models/qwen-prm-7b'
tok=AutoTokenizer.from_pretrained(path,trust_remote_code=True)
model=AutoModel.from_pretrained(path,trust_remote_code=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
sep=tok.encode('<extra_0>',add_special_tokens=False)[0];pad=tok.pad_token_id if tok.pad_token_id is not None else 0
out=ROOT/'rebuttal/scores';meta={'mode':'problem plus current step only','seconds':{}}
with torch.inference_mode():
    for sub in [x for x in ['gsm8k','math','olympiadbench','omnimath'] if not (out/f'local_{x}.npz').exists()]:
        data=json.loads((ROOT/f'data/ProcessBench/{sub}.json').read_text());items=[];t0=time.time()
        for gi,ex in enumerate(data):
            for t,step in enumerate(ex['steps']):
                msgs=[{'role':'system','content':'Please reason step by step, and put your final answer within \\boxed{}.'},{'role':'user','content':ex['problem']},{'role':'assistant','content':step+'<extra_0>'}]
                ids=tok.encode(tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=False),add_special_tokens=True)[:4096]
                items.append((gi,t,ex['label'],ids))
        order=list(np.argsort([len(i[3]) for i in items]));res=np.empty(len(items));batches=[];cur=[]
        for i in order:   # token budget per batch keeps memory inside VRAM
            if cur and (len(cur)+1)*len(items[i][3])>12000: batches.append(cur);cur=[]
            cur.append(i)
        batches.append(cur)
        for idx in batches:
            L=max(len(items[i][3]) for i in idx)
            x=torch.full((len(idx),L),pad,dtype=torch.long);m=torch.zeros((len(idx),L),dtype=torch.long)
            for r,i in enumerate(idx): ids=items[i][3];x[r,:len(ids)]=torch.tensor(ids);m[r,:len(ids)]=1
            lg=model(input_ids=x.cuda(),attention_mask=m.cuda(),use_cache=False)[0].float()
            for r,i in enumerate(idx):
                ids=items[i][3];p=max(j for j,v in enumerate(ids) if v==sep);res[i]=float(lg[r,p,0]-lg[r,p,1])
        np.savez_compressed(out/f'local_{sub}.npz',raw=res,group=np.array([i[0] for i in items]),step_idx=np.array([i[1] for i in items]),first_error=np.array([i[2] for i in items]))
        meta['seconds'][sub]=time.time()-t0;print(sub,len(items),f'{time.time()-t0:.0f}s',flush=True)
(out/'local_meta.json').write_text(json.dumps(meta,indent=1))
