"""Replay and score both decoded and validated evidence selections."""
from collections import Counter
import json,re,sys,math
from pathlib import Path
import numpy as np
from fit_data import HERE,RUN,read,digest,minutes
from freeze import build
from statistics import median

EVIDENCE=HERE/"evidence"
CANDIDATES=("primary","repeat","small","slow")
RULE=re.compile(
    r"\b(?:action|decision|decided|agreed|will|must|deadline|confirmed|approved|assigned|"
    r"committed|responsible|due|disputed|conflicting|unresolved)\b",re.I)


def align(rows,observed):
    assert [r["id"] for r in rows]==[x["id"] for x in observed]
    for r,o in zip(rows,observed,strict=True):
        assert len(o['windows'])==len(minutes.windows(r['lines']))
        assert all(w['lines']==len(chunk) for w,chunk in zip(o['windows'],minutes.windows(r['lines']),strict=True))
    return list(zip(rows,observed,strict=True))


def raw_outputs(row,record):
    raw=[]
    for i,window in enumerate(record['windows']):
        ids=minutes.parse(window['text'],window['lines'])
        if ids is None or window['stop']!='stop':return None
        raw.extend(x+i*minutes.WINDOW for x in ids)
    return raw


def verified(row,record):
    if any(w['stop']!='stop' for w in record['windows']):return None
    selected=minutes.verify(row['lines'],[w['text'] for w in record['windows']])
    rendered=minutes.render(row['lines'],selected)
    if selected:
        expected=['- '+row['lines'][i-1] for i in selected]
        assert rendered.splitlines()[1:]==expected
    elif selected==[]:
        assert rendered=="I couldn't identify a confirmed decision or action in these notes."
    else:
        assert rendered=="I couldn't verify the selection. Please check the original notes."
    return selected


def rule(row):
    return [i for i,line in enumerate(row['lines'],1) if RULE.search(line)]


def score(rows,guesses):
    exact=malformed=tp=fp=fn=span=errors_on_empty=0
    by_kind={}
    for row,hyp in zip(rows,guesses,strict=True):
        expected=row['gold']
        malformed+=hyp is None
        exact+=hyp==expected
        errors_on_empty+=not expected and bool(hyp)
        if 'kind' in row:
            sub=by_kind.setdefault(row['kind'],dict(n=0,exact=0))
            sub['n']+=1
            sub['exact']+=hyp==expected
        gold=set(expected)
        predicted=set(hyp or [])
        span+=len(row['lines'])
        tp+=len(gold&predicted)
        fp+=len(predicted-gold)
        fn+=len(gold-predicted)
    return dict(n=len(rows),exact=exact,invalid=malformed,spurious_when_empty=errors_on_empty,
                statements=span,true_positive=tp,false_positive=fp,false_negative=fn,
                precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn),by_type=by_kind)


def training(path):
    data=read(HERE/'dev.jsonl')
    trials={}
    for name in ('base',)+CANDIDATES:
        pairs=align(data,read(path/f'{name}-dev.jsonl'))
        result=score(data,[raw_outputs(x,y) for x,y in pairs])
        if name!='base':
            m=json.loads((path/name/'metadata.json').read_text())
            candidate=json.loads((path/name/'selected.json').read_text())
            loss=read(path/name/'loss.jsonl')
            steps=[48,96]+([144] if len(loss)==144 else [])
            matches=[]
            for step in steps:
                forced=json.loads((path/name/f'forced-{step}.json').read_text())
                assert forced['perfect']==sum(x['matched']==x['forced_tokens'] for x in forced['rows'])
                matches.append((forced['perfect'],forced['correct'],-step))
            winner=max(matches)
            assert candidate['step']==-winner[-1]
            assert m['train_sha256']==digest(HERE/'train.jsonl') and m['dev_sha256']==digest(HERE/'dev.jsonl')
            result.update(teacher_correct=[x[0] for x in matches],step=candidate['step'],best_exact=winner[0],
                          rate=m['lr'],rank=m['rank'],seed=m['seed'])
        trials[name]=result
    def key(name):
        x=trials[name]
        return x["exact"],x['best_exact'],-x['rank'],-CANDIDATES.index(name)
    return dict(trials=trials,selected=max(CANDIDATES,key=key))


def paired(rows,ref,new):
    delta=[int(y==r['gold'])-int(x==r['gold']) for r,x,y in zip(rows,ref,new,strict=True)]
    contrasts={}
    for key in ['project','group']:
        changes=Counter()
        for row,d in zip(rows,delta):changes[row[key]]+=d
        positive=sum(v>0 for v in changes.values())
        negative=sum(v<0 for v in changes.values())
        n=positive+negative
        p=min(1.,2*sum(math.comb(n,k) for k in range(min(positive,negative)+1))/(2**n))
        contrasts[key]=dict(n=len(changes),positive=positive,negative=negative,p=p)
        if key=='project':
            assert len(changes)*6==len(rows)
            samples=np.random.default_rng(451).choice(list(changes.values()),size=(20000,len(changes)),replace=True)
            contrasts[key]['interval']=np.quantile(samples.sum(axis=1)/len(rows),[.025,.975]).tolist()
    return dict(change=sum(delta)/len(delta),gain=delta.count(1),loss=delta.count(-1),by=contrasts)


def summary(path):
    result=training(path)
    rows=read(HERE/'challenge.jsonl')
    assert rows==list(build())
    records=[read(HERE/(s+'.jsonl')) for s in ('train','dev')]+[rows]
    cohorts=[{tuple(x["lines"]) for x in data} for data in records]
    assert all(not a&b for i,a in enumerate(cohorts) for b in cohorts[i+1:])
    result["distinct"]=[len(x) for x in cohorts]
    result["source_line_overlap"]=len({line for x in rows for line in x["lines"]}&
                                      {line for data in records[:2] for x in data for line in x["lines"]})
    predictions={'keywords':[rule(x) for x in rows]}
    for key,name in [('base','base'),('adapter',result['selected'])]:
        observed=read(path/f'{name}-challenge.jsonl')
        dev=read(path/f'{name}-dev.jsonl')
        assert {o['sha256'] for o in observed+dev}=={dev[0]['sha256']}
        pairs=align(rows,observed)
        predictions[key]=[raw_outputs(x,y) for x,y in pairs]
        predictions[key+'_checked']=[verified(x,y) for x,y in pairs]
    scores=result['scores']={key:score(rows,values) for key,values in predictions.items()}
    result['effects']={k:paired(rows,predictions[k],predictions[t]) for k,t in [
        ('base','adapter'),('base_checked','adapter_checked'),('keywords','adapter_checked')]}
    actual=scores['adapter_checked']
    result['eligible']=bool(actual['exact']>=.8*len(rows) and actual['spurious_when_empty']==0
        and actual['exact']>max(scores[k]['exact'] for k in ('keywords','base','base_checked')))
    return result


if __name__=="__main__":
    path=RUN if "--local" in sys.argv else EVIDENCE
    print(json.dumps(training(path) if '--select' in sys.argv else summary(path),indent=2,allow_nan=False))
