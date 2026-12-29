"""Separate learned selections from deterministic labels and later safety changes."""
from assess import HERE,EVIDENCE as EV,read,verified,align,score,minutes,training
from app.services import notes_guard as policy
from fit_data import ROOT,digest
import json,re,sys
import guard_first
import safety_rows,audit_rows


def cases():
    pick=training(EV)['selected']
    for src,obs in [('challenge',pick+'-challenge'),('safety','safety-raw'),('audit','audit-raw')]:
        rows=read(HERE/(src+'.jsonl'))
        observed=read(EV/(obs+'.jsonl'))
        assert {o['sha256'] for o in observed}=={(EV/'selection.lock').read_text().splitlines()[2].split()[0]}
        predictions=[verified(x,y) for x,y in align(rows,observed)]
        yield src,rows,predictions


def report():
    assert digest(HERE/'guard_first.py')==(EV/'guard.sha').read_text().split()[0]
    assert digest(ROOT/'app/services/notes_guard.py')==(EV/'policy.lock').read_text().splitlines()[1].split()[0]
    for k,data in [('audit',audit_rows),('safety',safety_rows)]:
        assert read(HERE/(k+'.jsonl'))==list(data.generate())
        for item,expected in json.loads((EV/(k+'-freeze.json')).read_text())['hashes'].items():
            assert digest(HERE/item)==expected
    results={}
    for src,rows,model in cases():
        scores={'selected':score(rows,model)}
        for name,module in [('first',guard_first),('release',policy)]:
            if src=='audit' and name=='first':continue
            for tag,guesses in [('rules',[[] for x in rows]),('combined',model)]:
                ids=[module.evidence(x['lines'],y) for x,y in zip(rows,guesses,strict=True)]
                data=score(rows,ids)
                conflicts=[(r,k) for r,k in zip(rows,ids,strict=True) if r['kind'].startswith(('disput','conflict'))]
                data['conflict_all_evidence']=sum(set(r['gold']).issubset(k or []) for r,k in conflicts)
                data['conflict_warnings']=sum(module.WARNING in module.guarded_text(r['lines'],k) for r,k in conflicts)
                scores[name+'_'+tag]=data
        results[src]=scores
    return results


def validate_http():
    picks=read(EV/'http-final.jsonl')
    assert all(r['equal_modes'] for r in picks)
    earlier=read(ROOT/'evaluation/round3/fixtures/meetings.jsonl')
    initial=read(EV/'http-notes.jsonl')[:12]
    assert len(earlier)==len(initial)==12
    first=last=0
    for row,a,b in zip(earlier,initial,picks[:12],strict=True):
        assert row['id']==a['id']==b['id']
        first+=all(row[key] in a['text'] for key in ('owner','city','day'))
        last+=all(row[key] in b['text'] for key in ('owner','city','day'))
    expected=[]
    for src,rows,model in cases():
        for row,selection in zip(rows,model,strict=True):
            ids=policy.evidence(row['lines'],selection)
            text=policy.guarded_text(row['lines'],ids)
            expected.append((row['id'],text))
    assert [(r['id'],r['text']) for r in picks[12:]]==expected
    return dict(pairs=len(picks),earlier_complete=first,revised_complete=last)


if __name__=="__main__":
    results=report()
    if '--http' in sys.argv:results['http']=validate_http()
    print(json.dumps(results,indent=2,allow_nan=False))
