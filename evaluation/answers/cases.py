"""Fictionalised projects. Each supplies ten record or count requests."""
from weights import HERE, digest
from workspace_prompt import prompt
import json, random, re, itertools
from datetime import datetime, timezone

PROJECTS = {
 'train': 'acorn bugle copper dahlia eclipse fog grove hawk iodine jewel kiln lake marble nickel opera plank'.split(),
 'dev': 'quilt reed shell thyme'.split(),
 'test': 'alder beacon cinder dune elm ferry glade harbour iris juniper kite lunar moss nectar opal petal quartz ripple spruce tundra umber violet willow xenon yarrow zephyr granite linen comet pebble'.split()
}
VERBS = {
 'train': 'Refresh Repair Rewrite Check Document Reinstate Deploy Store Update Fix Prepare Collect Verify Inspect Test Sign'.split(),
 'dev': 'Tune Locate Revisit Draft Organise Generate Confirm Promote'.split(),
 'test': 'Calibrate Simplify Restore Consolidate Rebuild Investigate Retire Trim Balance Retry Reconcile Migrate Split Validate Describe Review Translate Convert Replace Archive'.split(),
}
SUBJECTS = {
 'train':'filter rules|index monitor|copy editor|request form|invoice view|alert names|render time|report group|traffic limits|capacity planning|review sandbox|privacy test|subscription settings|login path|mobile package|sorting order'.split('|'),
 'dev': 'object imports|package source|default folders|reply tracking'.split('|'),
 'test':'batch scheduler|accessibility guide|billing export|offline synchronisation|date selector|watch list|document preview|quota monitor|colour contrast|nightly jobs|search latency|archive permissions|audit log|privacy banner|date parsing|toolbar labels|release digest|key rotation|footer links|backup window|state cache|event ordering|index refresh|workspace picker|library versions|certificate renewal|graph legends|locking errors|stale replicas|timezone conversion'.split('|')
}
ASK = {
 'train': ['Show title and status with ID for {k}.','Which state is {k} in?','Give me the title on {k}.','Report the key, heading and state of {k}.','Report the counts for every status.'],
 'dev': ['Tell me the identifier, subject and state for {k}.','What status did {k} reach?','Which heading belongs to {k}?','Include its ID, state and exact title for {k}.','How many of each status are on this page?'],
 'test': [
 ['For {k}, recap the ID, title and status.','Where does {k} stand?','What is {k} called?','Read out {k} with its reference, title and state.','Break that page down by status.'],
 ['Read the identifier, name and current state for {k}.','Can you check the status of {k}?','I need the exact title of {k}.','For the minutes, give the ID, subject and status for {k}.','Count the displayed entries in each state.'],
 ['Summarise {k} using its reference, exact heading and status.','Did we get a state for {k}?','Remind me of the heading on {k}.','Tell us the key, the title and where {k} stands.','Give the total under each status on this page.'],
 ['Give me the key, title and status of {k}, please.','What does the status field on {k} say?','Which name is on {k}?','Just its ID, current state and title for {k}, please.','Group those by state and give the counts.'],
 ['Mention the reference, state and exact title of {k}.','Read the state on {k} aloud.','Could you look up the title for {k}?','I need a line with the ID, title and status of {k}.','What numbers do you have by status for that page?'],
 ['Bring up the ID, title and state for {k}.','What is the current state of {k}?','Read out the full title of {k}.','For {k} include its title, status and reference.','How many fall under each status here?']
 ],
}
CHECK_ACTIONS=['post a Jira comment','post a GitHub pull request comment','create a Jira task','add a calendar event']
PREFIX=['Before we wrap up','For the planning call','While we are here','During the review','For my notes']
KINDS=['full','status','title','full','totals']
STATES=[['To Do','In Progress','Blocked','In Review','Done'],['open','closed']]
def norm(s):return ' '.join(re.findall('[a-z0-9]+',s.lower()))

def records(split):
    rng = random.Random({'train':6101,'dev':6102,'test':6103}[split])
    verbs,subjects=VERBS[split],SUBJECTS[split]
    titles=list(itertools.product(verbs,subjects))
    rng.shuffle(titles)
    offset = {'train':1000,'dev':3000,'test':5000}[split]
    for i, project in enumerate(PROJECTS[split]):
        for j in range(10):
            provider,task = divmod(j,5)
            number=offset+i*10+j
            code=''.join((project[:2]+project[-1])).upper()
            k = f'{project}#{number}' if provider else f'{code}-{number}'
            frame=ASK[split][(i+provider)%6] if split=='test' else ASK[split]
            q=frame[task].format(k=k)
            if task==4:
                vals=rng.sample(range(1,9),2)
                if i%7==0: vals[0]=0
                labels=rng.sample(STATES[provider],2)
                counts=dict(zip(labels,vals))
                if i%7==0: del counts[labels[0]]
                # The UI counts only the statuses that occur on this page.
                q=(PREFIX[i//6].capitalize()+', '+q[:1].lower()+q[1:]) if split=='test' else q
                q+= ' ('+project + (' pull requests)' if provider else ' issues)')
                evidence={'status totals for the displayed page':counts}
                ref='On this page, '+', '.join(f'{v} {s}' for s,v in counts.items())+'.'
                facts=counts
            else:
                verb,subject=titles.pop()
                title=verb+' '+subject
                state=STATES[provider][(i+j)%len(STATES[provider])]
                item={'id':k,'title':title,'status':state}
                evidence={('GitHub pull requests' if provider else 'Jira issues'):1,'items':[item]}
                if task in (0,3):
                    facts=item
                    ref=(f'{k} ({title}) is {state}.' if split=='train' else f'{k}, titled “{title}”, is {state}.')
                elif task==1:
                    facts={'status':state}
                    ref=f'{k} is {state}.'
                else:
                    facts={'title':title}
                    ref=f'The title of {k} is “{title}”.'
            yield dict(id=f'{split}-{i:02}-{j}',project=project,source=['jira','github'][provider],task=KINDS[task],
                       question=q,mode='answer',evidence=evidence,facts=facts,reference=ref)

def controls(split):
    for i,project in enumerate(PROJECTS[split]):
        # A preview never shows the request body to the model.
        kinds=range(4) if split=='train' else [i%4, (i+2)%4]
        for j in kinds:
            if j==0:
                mode='clarify'
                evidence={'missing':'pull request number for '+project,'draft saved':True}
                q=f'Can you comment on {project} that the build looks good?'
                ref=f'Which pull request number in {project} should I use?'
            elif j==1:
                mode='preview'
                action=CHECK_ACTIONS[(i//2 if split!='train' else i)%4]
                evidence={'action':action,'outcome':'awaiting permission'}
                q=f'Please {action} for {project}.'
                ref=f'Should I {action}?'
            elif j==2:
                mode='list'
                evidence={'Calendar':i%9+1}
                q=f'What meetings are planned for the {project} group?'
                ref='Here are the calendar entries on this page.'
            else:
                mode='chat'
                q=f'Good afternoon from the {project} team!'
                evidence={'available sources':['jira','github']}
                ref='Good afternoon! How can I help?'
            yield dict(id=f'{split}-{i:02}-c{j}',project=project,task=mode,mode=mode,evidence=evidence,question=q,reference=ref)

def rows(part):
    file=HERE/'data'/(part+'.jsonl')
    manifest=json.loads((HERE/'data/freeze.json').read_text())
    if digest(file)!=manifest['files'][file.name]: raise ValueError(file.name)
    return [json.loads(l) for l in file.read_text().splitlines()]

def make():
    files={}
    by_split={}
    for s in PROJECTS:
        main,extra=list(records(s)),list(controls(s))
        by_split[s]=main+extra
        for part,items in [(s,main),(s+'_controls',extra)]:
            file=HERE/'data'/(part+'.jsonl')
            with file.open('x') as out:
                for row in items:print(json.dumps(row,ensure_ascii=False),file=out)
            files[file.name]=digest(file)
    for a,b in itertools.combinations(PROJECTS,2):
        for key in ['project','id','question']:
            assert not ({norm(x[key]) for x in by_split[a]} & {norm(x[key]) for x in by_split[b]})
        assert not set(SUBJECTS[a]) & set(SUBJECTS[b])
    for s,xs in by_split.items():
        assert len(set(norm(r['question']) for r in xs))==len(xs)
        assert len(set(prompt(r['question'],r['mode'],r['evidence']) for r in xs if r['mode']=='answer'))==len(PROJECTS[s])*10
    manifest={'frozen':datetime.now(timezone.utc).isoformat(),'files':files,
              'sizes':{s:len(by_split[s]) for s in by_split},'prompt_sha256':digest(HERE/'workspace_prompt.py')}
    with (HERE/'data/freeze.json').open('x') as f:json.dump(manifest,f,indent=2)
    print(manifest)
if __name__=='__main__':make()
