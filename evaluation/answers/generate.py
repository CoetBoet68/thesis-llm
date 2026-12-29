"""Replay the released prompt, changing only weights and the Qwen3 chat suffix."""
import argparse, sys, time, json, os, resource
from datetime import datetime, timezone
from llama_cpp import Llama,__version__
from cases import prompt, rows
from weights import WORK, HERE, verified, digest
from workspace_prompt import compose
from types import SimpleNamespace
STOP = (
    "<|im_end|>", "<|im_start|>", "<|endoftext|>",
    "<|user|>", "<|assistant|>", "<|system|>", "</|assistant|>",
    '{"question":', '[USER PROMPT]', '[API RESPONSE JSON]',
    'Answer the question briefly in Markdown using only the supplied records.',
)
def now():return datetime.now(timezone.utc).isoformat()
def run(model,split,layers):
    if digest(HERE/'workspace_prompt.py')!=json.loads((HERE/'data/freeze.json').read_text())['prompt_sha256']:
        raise ValueError('workspace prompt changed')
    if split=='test' and not (WORK/'selection.json').exists():
        raise ValueError('Select a candidate on development before opening the test split')
    adapter=WORK/'workspace.gguf' if model=='adapted' else None
    file=verified('released' if adapter else model)
    meta=dict(model=model,sha256=digest(file),adapter_sha256=digest(adapter) if adapter else None,
              bytes=file.stat().st_size+(adapter.stat().st_size if adapter else 0),start=now(),
              llama_cpp=__version__,layers=layers,threads=4,platform=sys.platform)
    llm=Llama(model_path=str(file),lora_path=str(adapter) if adapter else None,
              n_threads=4,n_threads_batch=4,n_gpu_layers=layers,n_ctx=2048,verbose=False,seed=6100)
    label=model+'-'+split
    with (WORK/(label+'.jsonl')).open('x') as out:
        for i,row in enumerate(rows(split)+rows(split+'_controls')):
            item=SimpleNamespace(prompt=row['question'],api=SimpleNamespace(response=row))
            seed=6100+i
            result={}
            def invoke(query,**opts):
                if model in {'small','medium'}:
                    query+='<think>\n\n</think>\n\n'
                result.update(llm(query,seed=seed,**opts))
                return result
            start=time.monotonic()
            text=compose(invoke,item,STOP)
            elapsed=time.monotonic()-start
            print(json.dumps(dict(id=row['id'],seed=seed,text=text,seconds=round(elapsed,6),
                              stop=result['choices'][0]['finish_reason'],usage=result['usage']),ensure_ascii=False),file=out,flush=True)
    meta.update(end=now(),peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (WORK/(label+'.json')).write_text(json.dumps(meta,indent=2)+'\n')
    llm.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['released','adapted','small','medium'])
    p.add_argument('split',choices=['test','dev'])
    p.add_argument('--layers',type=int,default=-1 if sys.platform=='darwin' else 0)
    args=p.parse_args()
    run(args.model,args.split,args.layers)
