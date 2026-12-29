"""BERTScore on saved outputs, including a deliberately mismatched-reference control."""
import argparse, csv, os, json
from pathlib import Path
from weights import WORK,HERE,digest,verified
from cases import rows
from score import MODELS,read
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'

def compare(model,source,output,device='cpu'):
    import torch, bert_score
    torch.manual_seed(6130)
    torch.set_num_threads(4)
    predicted=read('test',model,source)[0]
    examples=rows('test')
    n=len(examples)
    candidates=[r['text'] for r in predicted[:n]]
    gold=[r['reference'] for r in examples]
    references=gold+gold[10:]+gold[:10]
    v=verified('scorer').parent
    p,r,f=bert_score.score(candidates+candidates,references,model_type=str(v),num_layers=17,
                            device=device,batch_size=24,idf=False,use_fast_tokenizer=False)
    assert torch.isfinite(f).all() and len(f)==2*n
    table=Path(bert_score.__file__).resolve().parent/'rescale_baseline/en/roberta-large.tsv'
    with table.open() as inp:
        baseline=float(next(x for x in csv.DictReader(inp) if x['LAYER']=='17')['F'])
    with (output/(model+'-similarity.jsonl')).open('x') as out:
        for i,row in enumerate(examples):
            print(json.dumps(dict(id=row['id'],precision=p[i].item(),recall=r[i].item(),f1=f[i].item(),
                                  rescaled=(float(f[i])-baseline)/(1.-baseline),mismatched=f[i+n].item())),file=out)
    print(model,device,baseline, f[:n].mean().item(),f[n:].mean().item(),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--model',choices=MODELS)
    a.add_argument('--source',type=Path,default=HERE/'evidence')
    a.add_argument('--output',type=Path,default=WORK)
    a.add_argument('--device',default='cpu')
    args=a.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for model in ([args.model] if args.model else MODELS):
        compare(model,args.source,args.output,args.device)
