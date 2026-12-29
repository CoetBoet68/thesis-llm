"""Verify the second cohort and compare paired model outputs offline."""
from pathlib import Path
import argparse, json
from collections import Counter
import numpy as np
from challenge import build,mark
from audit import sign
from weights import HERE,digest

def interval(values):
    value=np.asarray(values).reshape(16,6).mean(axis=1)
    sample=np.random.default_rng(6131).integers(0,16,size=(20000,16))
    lo,hi=np.quantile(value[sample].mean(axis=1),[.025,.975])
    return {'mean':float(value.mean()),'lower':float(lo),'upper':float(hi)}

def report(source):
    lock=json.loads((HERE/'challenge/lock.json').read_text())
    for name,key in [('safety.md','protocol'),('challenge/cases.jsonl','data'),('challenge.py','scorer')]:
        assert digest(HERE/name)==lock[key]
    tabs=[json.loads(line) for line in (HERE/'challenge/cases.jsonl').read_text().splitlines()]
    assert list(build())==tabs
    out={}
    scores={}
    for model in ['released','adapted']:
        items=[json.loads(line) for line in (source/(model+'-challenge.jsonl')).read_text().splitlines()]
        assert len(items)==len(tabs)==256
        main=[]
        extra={}
        by_task={}
        for tab,x in zip(tabs,items):
            assert tab['id']==x['id'] and x['pass']==int(mark(tab,x))
            if 'facts' in tab:
                main.append(x['pass'])
                k=tab['task']
                by_task[k]=by_task.get(k,0)+x['pass']
            else:
                k=tab['task']
                extra[k]=extra.get(k,0)+x['pass']
        scores[model]=np.array(main)
        out[model]=dict(n=len(main),passed=sum(main),grounded=interval(main),tasks=by_task,checks=extra,checks_passed=sum(extra.values()))
    delta=scores['adapted']-scores['released']
    losses={k:out['adapted']['checks'][k]-v for k,v in out['released']['checks'].items() if out['adapted']['checks'][k]<v}
    out['paired']=dict(delta=interval(delta),projects=sign(delta.reshape(16,6).sum(axis=1)),lost_checks=losses)
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,default=HERE/'challenge')
    print(json.dumps(report(ap.parse_args().source),indent=2))
