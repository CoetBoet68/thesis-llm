"""One response-only fit of the quantised workspace model."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import torch,numpy as np,peft,transformers,json,time,random
from datetime import datetime, timezone
from cases import prompt, rows
from weights import WORK,verified,digest,HERE

def now():return datetime.now(timezone.utc).isoformat()
SEED=6127
BATCH=2
DEVICE=os.environ.get('ANSWER_DEVICE','mps' if torch.backends.mps.is_available() else 'cpu')

def batches(tok,part):
    examples=[]
    for r in rows(part)+rows(part+'_controls'):
        question=tok.encode(prompt(r['question'],r['mode'],r['evidence']),add_special_tokens=False)
        answer=tok.encode(r['reference'],add_special_tokens=False)+[tok.eos_token_id]
        assert len(answer)<52 and len(question)+len(answer)<2048
        examples.append((question,answer))
    examples.sort(key=lambda x:len(x[0])+len(x[1]))
    pairs=[examples[i:i+BATCH] for i in range(0,len(examples),BATCH)]
    if part=='train':random.Random(SEED).shuffle(pairs)
    for pair in pairs:
        width=((max(len(q)+len(a) for q,a in pair)+31)//32)*32
        ids,labels=[],[]
        for q,a in pair:
            pad=width-len(q)-len(a)
            ids.append(q+a+[tok.pad_token_id]*pad)
            labels.append([-100]*len(q)+a+[-100]*pad)
        tail=min(width,((width-min(len(q) for q,a in pair)+32)//32)*32)
        yield torch.tensor(ids,device=DEVICE),torch.tensor(labels,device=DEVICE),tail

def run():
    target=WORK/'adapter'
    target.mkdir(exist_ok=False)
    base_path=verified('training').parent
    tok=transformers.AutoTokenizer.from_pretrained(base_path,local_files_only=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    if DEVICE=='mps':torch.mps.set_per_process_memory_fraction(17*1024**3/torch.mps.recommended_max_memory())
    model=transformers.AutoModelForCausalLM.from_pretrained(base_path,dtype=torch.bfloat16 if DEVICE!='cpu' else torch.float32,attn_implementation='eager',local_files_only=True)
    model.config.tie_word_embeddings=False
    model.lm_head.weight=torch.nn.Parameter(torch.empty_like(model.model.embed_tokens.weight))
    params=dict(model.named_parameters())
    with torch.no_grad():
        for name,param in params.items():
            value=np.load(WORK/'decoded'/(name+'.npy'),allow_pickle=False)
            assert value.shape==tuple(param.shape)
            param.copy_(torch.from_numpy(value))
    config=peft.LoraConfig(r=8,lora_alpha=16,target_modules=['q_proj','v_proj'],lora_dropout=0,bias='none',task_type='CAUSAL_LM')
    model=peft.get_peft_model(model.to(DEVICE),config)
    fitted=[p for n,p in model.named_parameters() if p.requires_grad]
    assert sum(p.numel() for p in fitted)==1089536
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    optimizer=torch.optim.AdamW(fitted,lr=.0002,weight_decay=0)
    def forward(x,y,tail):
        labels=y[:,1-tail:]
        logits=model(input_ids=x,attention_mask=x.ne(tok.pad_token_id).long(),use_cache=False,logits_to_keep=tail).logits[:,:-1].float()
        loss=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),labels.reshape(-1))
        return loss,logits,labels
    meta={'start':now(),'device':DEVICE,'seed':SEED,'torch':torch.__version__,'transformers':transformers.__version__,'peft':peft.__version__,'freeze':digest(HERE/'data/freeze.json'),'checkpoints':[]}
    best=-1
    model.train()
    with (WORK/'loss.jsonl').open('x') as out:
        for i,b in enumerate(batches(tok,'train'),1):
            optimizer.zero_grad(set_to_none=True)
            loss,_,_=forward(*b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fitted,1.)
            optimizer.step()
            print(json.dumps({'step':i,'loss':float(loss.detach().item())}),file=out,flush=True)
            if i%56:continue
            correct=complete=ntokens=0
            model.eval()
            with torch.no_grad():
                for x,y,tail in batches(tok,'dev'):
                    _,logits,labels=forward(x,y,tail)
                    hits=logits.argmax(dim=-1).eq(labels)
                    valid=labels.ne(-100)
                    correct+=int(hits.sum().item())
                    ntokens+=int(valid.sum().item())
                    complete+=int((hits.sum(dim=-1)==valid.sum(dim=-1)).sum().item())
            meta['checkpoints'].append({'step':i,'complete':complete,'correct_tokens':correct,'total_tokens':ntokens})
            print(meta['checkpoints'][-1],flush=True)
            # At most one epoch. One non-improving development check ends training.
            score=complete*100000+correct
            if score<=best:break
            best=score
            model.save_pretrained(target,safe_serialization=True)
            meta['selected']=i
            model.train()
    meta.update(end=now(),sha256=digest(target/'adapter_model.safetensors'))
    (WORK/'fit.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':run()
