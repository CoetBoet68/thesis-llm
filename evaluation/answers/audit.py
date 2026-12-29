"""Recompute paired statistics from the archived texts and semantic scores."""
import argparse, json, statistics, math
from collections import Counter
from pathlib import Path
import numpy as np
from score import read, MODELS
from weights import HERE,digest
from cases import rows, norm, records, controls, prompt

def estimate(values):
    values=np.asarray(values,dtype=float)
    assert values.shape == (300,)
    groups=values.reshape(30,10).mean(axis=1)
    draws=np.random.default_rng(6130).integers(0,30,size=(20000,30))
    interval=np.quantile(groups[draws].mean(axis=1),[.025,.975])
    return dict(mean=float(values.mean()),lower=float(interval[0]),upper=float(interval[1]))

def sign(values):
    gain=sum(v>0 for v in values)
    loss=sum(v<0 for v in values)
    n=gain+loss
    tail=sum(math.comb(n,i) for i in range(min(gain,loss)+1))
    return dict(gain=int(gain),loss=int(loss),tied=int(len(values)-n),p=min(1.,2.*tail/2**int(n)))

def freeze(source):
    choice=json.loads((source/'selection.json').read_text())
    for name,value in choice['hashes'].items():
        if digest(HERE/name)!=value:raise ValueError(name)
    for model in MODELS:
        if digest(source/(model+'-dev.jsonl'))!=choice['scores'][model]['outputs']:raise ValueError(model)
        _,scores,extra=read('dev',model,source)
        assert sum(r['grounded'] for r in scores)==choice['scores'][model]['grounded']
        assert sum(r['pass'] for r in extra)==choice['scores'][model]['control_pass']
        assert choice['time'] <= json.loads((source/(model+'-test.json')).read_text())['start']
    for part in ['train','dev','test']:
        assert rows(part)==list(records(part)) and rows(part+'_controls')==list(controls(part))
    for extract in [lambda x:norm(x['question']),lambda x:prompt(x['question'],x['mode'],x['evidence'])]:
        before={extract(x) for part in ['train','dev'] for x in rows(part)}
        test={extract(x) for x in rows('test')}
        assert len(test)==300 and not test & before
    return choice['selected']

def analyse(source,sim,export=None):
    selected=freeze(source)
    numbers={}
    rows_by_model={}
    for model in MODELS:
        pred,results,controls_=read('test',model,source)
        semantics=[json.loads(line) for line in (sim/f'{model}-similarity.jsonl').read_text().splitlines()]
        assert [x['id'] for x in results]==[x['id'] for x in semantics]
        merged=[{**a,**b} for a,b in zip(results,semantics)]
        rows_by_model[model]=merged
        if export:
            with (export/(model+'-checks.jsonl')).open('w') as out:
                for record in results+controls_:print(json.dumps(record),file=out)
        meta=json.loads((source/(model+'-test.json')).read_text())
        data={k:estimate([x[k] for x in merged]) for k in ['grounded','f1','rescaled','mismatched']}
        data['n']=len(merged)
        data['passed']=sum(x['grounded'] for x in merged)
        data['fields']={k:sum(x[k] for x in merged) for k in ['matched','required']}
        data['paired_similarity_gap']=estimate([x['f1']-x['mismatched'] for x in merged])
        data['flags']=dict(Counter(s for x in merged for s in x['flags']))
        data['by_subgroup']={}
        for grouping in ['source','task']:
            for key in sorted({x[grouping] for x in merged}):
                block=[x for x in merged if x[grouping]==key]
                data['by_subgroup'][key]=[sum(x['grounded'] for x in block),len(block)]
        data['checks']={k:sum(x['pass'] for x in controls_ if x['task']==k) for k in sorted({x['task'] for x in controls_})}
        data['timing_s']={'median':statistics.median(r['seconds'] for r in pred[:300]),
                          'p95':float(np.quantile([r['seconds'] for r in pred[:300]],.95))}
        data['bytes']=meta['bytes']
        data['peak_rss']=meta['peak_rss']
        if model!='released':
            for field in ['grounded','f1']:
                delta=np.array([a[field]-b[field] for a,b in zip(merged,rows_by_model['released'])])
                data[field+'_delta']=estimate(delta)
                if field=='grounded':
                    data['projects']=sign(delta.reshape(30,10).sum(axis=1))
                    # The count templates add a lead-in. Group on the shared stem.
                    stems=[np.array([(i+j//5)%6 for j in range(10)]) for i in range(30)]
                    stems=np.concatenate(stems)
                    data['stems']=sign([sum(delta[stems==i]) for i in range(6)])
        numbers[model]=data
    ranked=sorted(MODELS[1:],key=lambda model:numbers[model]['projects']['p'])
    bound=0.
    for i,model in enumerate(ranked):
        item=numbers[model]['projects']
        bound=max(bound,min(1.,(len(ranked)-i)*item['p']))
        item['holm']=bound
    return dict(development_choice=selected,systems=numbers)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=HERE/'evidence')
    p.add_argument('--similarity',type=Path)
    p.add_argument('--export',type=Path)
    args=p.parse_args()
    if args.export:args.export.mkdir(parents=True,exist_ok=True)
    data=analyse(args.source,args.similarity or args.source,args.export)
    out=json.dumps(data,indent=2)+'\n'
    if args.export:(args.export/'summary.json').write_text(out)
    else:print(out,end='')
