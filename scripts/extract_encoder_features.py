'Sample distinct Math-Shepherd problems and cache local-step encoder features.'
import argparse
import json
import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
from measure_epsilon import parse_record

ROOT=Path(__file__).resolve().parents[1]

def sample_examples(n=1000, seed=20260912, task='MATH'):
    df=pd.read_parquet(ROOT/'data/math_shepherd/shard0.parquet')
    pool={}
    for row_id,row in df[df.task==task].iterrows():
        text=row['input']; first=re.search(r'Step\s+1:',text)
        if not first: continue
        question=text[:first.start()].strip()
        steps=re.findall(r'Step\s+\d+:\s*(.*?)\s+ки(?=\n|$)',text,re.DOTALL)
        labels=re.findall(r'[+\-](?=\n|$)',row['label'])
        if len(steps)!=len(labels) or len(steps)<2 or not question: continue
        pool.setdefault(question,[]).append({'row_id':int(row_id),'question':question,'steps':steps,'labels':[int(x=='-') for x in labels]})
    rng=np.random.default_rng(seed); questions=sorted(pool)
    chosen=rng.choice(len(questions),size=min(n,len(questions)),replace=False)
    examples=[pool[questions[i]][int(rng.integers(len(pool[questions[i]])))] for i in chosen]
    # The fixed sample is validated against the stricter measurement parser.
    # Raising, rather than silently replacing a sampled record, preserves the sampling record.
    for ex in examples:
        row=df.loc[ex['row_id']]; problem,labels=parse_record(row['input'],row['label'])
        if problem!=ex['question'] or labels!=ex['labels']: raise ValueError('Sample parsing mismatch')
    return examples,{'eligible_distinct_problems':len(pool),'eligible_trajectories':sum(map(len,pool.values())),'seed':seed,'task':task,'selected_sample_strictly_validated':True}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True); ap.add_argument('--name',required=True); ap.add_argument('--n',type=int,default=1000); ap.add_argument('--batch-size',type=int,default=12); ap.add_argument('--task',choices=['MATH','GSM8K'],default='MATH')
    args=ap.parse_args(); outdir=ROOT/'results/probes'; outdir.mkdir(parents=True,exist_ok=True)
    manifest=outdir/('sample.json' if args.task=='MATH' else 'sample_gsm8k.json')
    if manifest.exists():
        dat=json.loads(manifest.read_text()); examples=dat['examples']
        if len(examples)!=args.n: raise ValueError('Existing sample size differs')
    else:
        examples,meta=sample_examples(args.n,task=args.task); manifest.write_text(json.dumps({'metadata':meta,'examples':examples},ensure_ascii=False)+'\n')
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    torch.set_num_threads(8)
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    tok.padding_side='right'
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    items=[]
    for group,ex in enumerate(examples):
        for position,(step,label) in enumerate(zip(ex['steps'],ex['labels'])):
            text='Problem: '+ex['question']+'\nCurrent reasoning step: '+step
            ids=tok.encode(text,add_special_tokens=True)
            if len(ids)>model.config.max_position_embeddings: raise ValueError('Input exceeds checkpoint context')
            items.append((ids,label,group,position))
    order=sorted(range(len(items)),key=lambda j:len(items[j][0])); feats=np.empty((len(items),model.config.hidden_size),dtype=np.float32)
    started=time.time(); max_tokens=0
    with torch.inference_mode():
        for start in range(0,len(order),args.batch_size):
            inds=order[start:start+args.batch_size]
            batch=tok.pad({'input_ids':[items[j][0] for j in inds]},padding=True,return_tensors='pt').to('cuda')
            out=model(**batch,output_hidden_states=True,use_cache=False)
            last=batch['attention_mask'].sum(1)-1
            selected=out.hidden_states[-6][torch.arange(len(inds),device='cuda'),last].float().cpu().numpy()
            feats[inds]=selected; max_tokens=max(max_tokens,int(batch['input_ids'].shape[1]))
            if start % (args.batch_size*50)==0: print(f'{args.name}: {start}/{len(items)} steps, {time.time()-started:.1f}s',flush=True)
    np.savez_compressed(outdir/f'features_{args.name}.npz',X=feats,y=np.array([i[1] for i in items]),group=np.array([i[2] for i in items]),step_idx=np.array([i[3] for i in items]))
    meta={'model':args.model,'task':args.task,'n_problems':len(examples),'n_steps':len(items),'layer':-6,'token':'last nonpadding','input':'problem plus current step','max_input_tokens':max_tokens,'seconds':time.time()-started,'dtype':'bfloat16','batch_size':args.batch_size,'cuda_peak_gib':torch.cuda.max_memory_allocated()/2**30}
    (outdir/f'features_{args.name}.json').write_text(json.dumps(meta,indent=2)+'\n'); print(json.dumps(meta,indent=2),flush=True)

if __name__=='__main__': main()
