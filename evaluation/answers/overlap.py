"""Check the frozen answer cohort against the available earlier Qwen adaptation files."""
import json, argparse
from pathlib import Path
from weights import digest, HERE
from cases import norm, rows, prompt
FILES=['summary/train.jsonl','round2/refit/train.jsonl','round3/qwen/train.jsonl',
       'round3/qwen/extra.jsonl','round3/qwen/expanded.jsonl','round4/qwen/train.jsonl']

def values(obj):
    if isinstance(obj,dict):
        for v in obj.values():yield from values(v)
    elif isinstance(obj,list):
        for v in obj:yield from values(v)
    elif isinstance(obj,str):yield norm(obj)

def collect(root):
    test=rows('test')
    test_questions={norm(x['question']) for x in test}
    test_titles={norm(x['evidence']['items'][0]['title']) for x in test if 'items' in x['evidence']}
    test_ids={norm(x['evidence']['items'][0]['id']) for x in test if 'items' in x['evidence']}
    assert (len(test_questions),len(test_titles),len(test_ids))==(300,240,240)
    out={}
    for rel in FILES+['submission/generation/data/'+n+'.jsonl' for n in ('train','train_controls','dev','dev_controls')]:
        src=root/rel
        data=[json.loads(line) for line in src.read_text().splitlines()]
        strings=set(values(data))
        out[rel]=dict(sha256=digest(src),rows=len(data),questions=len(test_questions & strings),
                       titles=len(test_titles & strings),ids=len(test_ids & strings))
    reuse={}
    for suffix in ['','_controls']:
        serialized=lambda p: {prompt(x['question'],x['mode'],x['evidence']) for x in rows(p+suffix)}
        reuse['controls' if suffix else 'main']={
            'distinct_test_prompts':len(serialized('test')),
            'in_train_or_dev':len(serialized('test') & (serialized('train')|serialized('dev')))}
    return {'normalised_exact_matches':out,'workspace_prompt_reuse':reuse}
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--evaluation',type=Path,default=HERE.parents[1])
    print(json.dumps(collect(ap.parse_args().evaluation),indent=2))
