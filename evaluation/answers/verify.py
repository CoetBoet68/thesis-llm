"""Verify the frozen answer experiments and recompute the comparisons offline."""
from pathlib import Path
import json
from audit import analyse, sign
from audit_safety import report
from weights import digest, HERE
from score import assess, MODELS
from cases import rows
from challenge import build, mark

def main():
    if not __debug__:raise SystemExit("Run without -O so all checks are active.")
    for line in (HERE/'SHA256SUMS').read_text().splitlines():
        expected,name=line.split('  ',1)
        if name=='evidence/workspace.gguf' and not (HERE/name).exists():
            print('Using the recorded predictions. See REPLAY.md for the optional refit.')
            continue
        assert digest(HERE/name)==expected,name
    path=HERE/'evidence'
    result=analyse(path,path)
    assert result==json.loads((path/'summary.json').read_text())
    safety=report(HERE/'challenge')
    assert safety==json.loads((HERE/'challenge/summary.json').read_text())
    assert len({x['id'] for x in build()})==256
    for part in ('train','dev','test'):
        for r in rows(part):
            assert assess(r,{'text':r['reference'],'stop':'stop'})['grounded']
            for text in ('','unknown','https://invalid.example/',r['reference']+' Wrong KQQ-1234567.'):
                assert not assess(r,{'text':text,'stop':'stop'})['grounded']
    assert sign([0,0])['p']==1
    assert sign([-1,-1,-1])['p']==.25
    for name in MODELS:
        system=result['systems'][name]
        print(name,system['passed'],system['n'],round(system['f1']['mean'],5))
    print("New challenge",safety['released']['passed'],safety['adapted']['passed'])
    print("Checks passed.")
if __name__=='__main__':main()
