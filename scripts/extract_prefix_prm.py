'Score fixed reasoning traces with the official frozen Qwen process reward model.'
import os
os.environ.setdefault('HF_MODULES_CACHE', '/tmp/markov-prm-modules')
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer
ROOT=Path(__file__).resolve().parents[1]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model',default=str(ROOT/'models/qwen-prm-7b'));ap.add_argument('--prepare-only',action='store_true');args=ap.parse_args()
 tok=AutoTokenizer.from_pretrained(args.model,trust_remote_code=True,local_files_only=True)
 sep=tok.encode('<extra_0>',add_special_tokens=False)
 assert len(sep)==1
 records=[];lengths={};excluded=[]
 for task,manifest in [('math','sample.json'),('gsm','sample_gsm8k.json')]:
  examples=json.loads((ROOT/'results/probes'/manifest).read_text())['examples']
  lengths[task]=[]
  for group,ex in enumerate(examples):
   messages=[{'role':'system','content':'Please reason step by step, and put your final answer within \\boxed{}.'},{'role':'user','content':ex['question']},{'role':'assistant','content':'<extra_0>'.join(ex['steps'])+'<extra_0>'}]
   text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=False)
   ids=tok.encode(text,add_special_tokens=True)
   positions=[i for i,v in enumerate(ids) if v==sep[0]]
   assert len(positions)==len(ex['labels'])
   lengths[task].append(len(ids))
   if len(ids)>4096:
    excluded.append({'task':task,'group':group,'tokens':len(ids),'reason':'exceeds checkpoint context; no truncation'})
    continue
   records.append((task,group,ids,positions,ex['labels']))
 out=ROOT/'results/auroc';out.mkdir(exist_ok=True)
 protocol={'model':'Qwen/Qwen2.5-Math-PRM-7B','format':'official chat template and <extra_0> step separators','input':'problem and full causal reasoning prefix','score':'error logit minus correct logit at separator','dtype':'bfloat16','batch_size':1,'max_context':4096,'excluded':excluded,'lengths':{t:{'n':len(v),'max':max(v),'median':float(np.median(v))} for t,v in lengths.items()}}
 (out/'prefix_prm_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
 print(json.dumps(protocol),flush=True)
 if args.prepare_only:return
 torch.set_num_threads(4)
 model=AutoModel.from_pretrained(args.model,trust_remote_code=True,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
 rows={t:[] for t in lengths};start=time.time();checked=False
 with torch.inference_mode():
  for n,(task,group,ids,positions,y) in enumerate(records):
   x=torch.tensor([ids],device='cuda');logits=model(input_ids=x,use_cache=False)[0][0]
   selected=logits[positions].float().cpu().numpy()
   if not checked and len(positions)>=2:
    stop=positions[1]+1
    prefix=model(input_ids=x[:,:stop],use_cache=False)[0][0,positions[:2]].float().cpu().numpy()
    err=float(np.max(np.abs(prefix-selected[:2])))
    assert np.allclose(prefix,selected[:2],atol=.04,rtol=.02),err
    protocol['prefix_causality_check_max_abs_logit_difference']=err;checked=True
   for step,(label,pair) in enumerate(zip(y,selected)):
    raw=float(pair[0]-pair[1]);rows[task].append((raw,label,group,step))
   if n%100==0:print(f'PRM {n}/{len(records)} traces; {time.time()-start:.1f}s; allocated {torch.cuda.max_memory_allocated()/2**30:.2f} GiB',flush=True)
   if (n+1)%100==0:
    for t,rr in rows.items():
     if rr:
      a=np.array(rr);np.savez_compressed(out/f'prefix_prm_{t}_partial.npz',raw=a[:,0],y=a[:,1].astype(int),group=a[:,2].astype(int),step_idx=a[:,3].astype(int))
 for task,rr in rows.items():
  a=np.array(rr);np.savez_compressed(out/f'prefix_prm_{task}.npz',raw=a[:,0],y=a[:,1].astype(int),group=a[:,2].astype(int),step_idx=a[:,3].astype(int))
 protocol.update(seconds=time.time()-start,cuda_peak_gib=torch.cuda.max_memory_allocated()/2**30,n_scored={t:len(v) for t,v in rows.items()})
 (out/'prefix_prm_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');print(json.dumps(protocol),flush=True)
if __name__=='__main__':main()
