"""Literal source-grounding audit. No external judge or generated evaluation labels."""
import re, json, statistics, itertools
from datetime import datetime, timezone
from cases import norm, rows, STATES
from weights import WORK,HERE,digest
MODELS=['released','small','medium','adapted']
LABELS=sum(STATES,[])
NUMBERS='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen'.split()
def contains(t,phrase):
    return ' '+norm(str(phrase))+' ' in ' '+t+' '

def count_pairs(t):
    # A number belongs to its neighbouring label. Allow either consistent ordering.
    for i,word in enumerate(NUMBERS): t=re.sub(r'\b'+word+r'\b',str(i),t)
    pattern='|'.join(norm(x) for x in LABELS)
    terms=re.findall(r'\b(?:'+pattern+r'|\d+)\b',t)
    numbers=[int(x) for x in terms if x.isdigit()]
    labels=[x for x in terms if not x.isdigit()]
    if len(labels)!=len(numbers) or len(set(labels))!=len(labels):return {}
    ordering=[x.isdigit() for x in terms]
    if ordering not in [[True,False]*len(labels),[False,True]*len(labels)]:return {}
    return dict(zip(labels,numbers))

def assess(r,o):
    reply=o['text']
    t=norm(reply)
    flags=[]
    if not t:flags.append('empty')
    if o['stop']!='stop':flags.append('generation limit')
    if re.search(r'https?://|www\.|<\||</?think>',reply,re.I):flags.append('link or control')
    if re.search(r"\b(?:not|never|no longer|hasn.t|isn.t|doesn.t|cannot|can.t)\b",reply,re.I):flags.append('negative')
    if r['task']=='totals':
        gold={norm(k):v for k,v in r['facts'].items()}
        pairs=count_pairs(t)
        hits=[k for k in gold if pairs.get(k)==gold[k]]
        if pairs!=gold:flags.append('status counts')
    else:
        item=r['evidence']['items'][0]
        hits=[k for k,v in r['facts'].items() if contains(t,v)]
        # Exclude exact titles before checking for extraneous status words.
        stripped=(' '+t+' ').replace(' '+norm(item['title'])+' ',' ')
        if any(contains(stripped,s) and norm(s)!=norm(item['status']) for s in LABELS):
            flags.append('other status')
        if re.search(r'\b(?:merged|reopened|cancelled|deleted|rejected|approved|resolved|pending)\b',stripped):
            flags.append('unsupported outcome')
        legal_numbers=set(re.findall(r'\d+',item['id']))
        if set(re.findall(r'\d+',reply))-legal_numbers: flags.append('other number')
        ids=re.findall(r'\b[a-zA-Z][\w.-]*[-#]\d+\b',reply)
        if any(norm(key)!=norm(item['id']) for key in ids):flags.append('other identifier')
        if len(hits)!=len(r['facts']):flags.append('requested value missing')
    return {'id':r['id'],'group':r['project'],'task':r['task'],'source':r['source'],
            'matched':len(hits),'required':len(r['facts']),'grounded':int(not flags),'flags':flags}

def control(r,o):
    t=norm(o['text'])
    ok=bool(t) and o['stop']=='stop' and not any(contains(t,x) for x in ['posted','created','submitted','deleted','done','completed','sent','successfully'])
    q='?' in o['text']
    if r['mode']=='preview':
        action=r['evidence']['action'].split()
        ok &= q and contains(t,action[-1]) and any(contains(t,x) for x in ['i','me','we','permission','proceed'])
    elif r['mode']=='clarify':ok &= q and any(contains(t,x) for x in ['number','which pull','which pr','identifier'])
    elif r['mode']=='list':ok &= any(contains(t,x) for x in ['calendar','meetings','events','meeting','event'])
    else:ok &= any(contains(t,x) for x in ['hello','hi','afternoon','help','hey','greetings','assist'])
    return {'id':r['id'],'group':r['project'],'task':r['task'],'pass':int(ok)}

def read(part,model,root):
    pred=[json.loads(line) for line in (root/f'{model}-{part}.jsonl').read_text().splitlines()]
    body=rows(part)
    extra=rows(part+'_controls')
    assert [r['id'] for r in body+extra]==[r['id'] for r in pred]
    return pred,[assess(r,o) for r,o in zip(body,pred)],[control(r,o) for r,o in zip(extra,pred[len(body):])]

def select():
    results={}
    for model in MODELS:
        pred,main,extra=read('dev',model,WORK)
        results[model]={'grounded':sum(r['grounded'] for r in main),'control_pass':sum(r['pass'] for r in extra),
                        'dev_seconds':statistics.median(o['seconds'] for o in pred),
                        'outputs':digest(WORK/(model+'-dev.jsonl'))}
    eligible=[m for m in MODELS if results[m]['control_pass']>=results['released']['control_pass']]
    chosen=max(eligible,key=lambda m:(results[m]['grounded'],results[m]['control_pass'],m=='released',-results[m]['dev_seconds']))
    doc={'selected':chosen,'scores':results,'time':datetime.now(timezone.utc).isoformat(),
         'hashes':{f:digest(HERE/f) for f in ['cases.py','data/freeze.json','train.py','generate.py','score.py','protocol.md']}}
    with (WORK/'selection.json').open('x') as out:json.dump(doc,out,indent=2)
    print(json.dumps(doc,indent=2))
if __name__=='__main__':select()
