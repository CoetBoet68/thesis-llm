"""Synthetic training materials. This module has no imports from the test set."""
from pathlib import Path
import os,random,hashlib,json,sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUN=Path(os.environ.get("NOTES_RUN",ROOT/".local/research/runs/round4/qwen"))
sys.path.insert(0,str(ROOT))
from app.services import minutes

TASKS = (
    "review the release checklist|update the price list|confirm the event dates|obtain a quote|"
    "send the invoices|amend the privacy notice|merge the patches|review the customer survey|"
    "replace the router|revise the home page|prepare an inspection|organise a site visit|"
    "get a signed copy|file the annual return|renew the policy|demonstrate the dashboard|"
    "contact the supplier|create the schedule|check team availability|update the drawings|"
    "provide the specification|build the deployment image|visit the site|print the handouts"
).split("|")
PEOPLE = "Tom Mia Hazel Zoe Boris Beth Ajay Lila Luisa Dean Joris Jade Chris Tim Ruth Amy John Kate Kira Esme Tess Mae Ada Nico".split()
PLANS = ("use the indoor venue|ship on schedule|keep Monday free|drop the second phase|pause maintenance|"
         "upgrade the fleet|recruit two analysts|continue testing|suspend sales|use a second site|"
         "move to a monthly cycle|remove the banners|adopt flexible shifts|close the workshop|"
         "sponsor the archive|expand the pilot").split("|")
FILL = (
    "I was waiting for everyone to join.|Thanks for being here.|Nobody had other points to raise.|"
    "We have to leave the room soon.|The progress bar looks good.|That was already done.|"
    "Could someone check my microphone?|The client paid on time.|The app has a new logo.|"
    "The reception desk closes at five.|Most people worked from home last month.|"
    "The delivery had a long lead time.|The last call was recorded.|Sales were flat last year.|"
    "Thank you for sharing the minutes.|The first estimate was too high.|"
    "You may remember that presentation.|We saw the first draft of the drawing.|"
    "There was no meeting last week.|The last group left the door open.|"
    "The room has no projector.|The current queue has fifteen jobs.|"
    "See the chart on the screen.|Could you repeat that?|Have you seen the agenda?|"
    "The venue has an outdoor terrace.|The contract arrived yesterday.|I just saw your comment."
).split("|")


def rows(split,n):
    dev=split=="dev"
    rng=random.Random(31055 if dev else 881)
    def take(data,k):
        return rng.choice(data[-k:] if dev else data[:-k])
    for i in range(n):
        who=take(PEOPLE,5)
        other=who
        while other==who:
            other=take(PEOPLE,5)
        todo=take(TASKS,5)
        plan=take(PLANS,4)
        due=rng.choice(["Monday","Friday","the review","next Thursday","April","this afternoon","3 June","close of play"])
        action= rng.choice([
            f"{who} will {todo} by {due}.",f"{who} is responsible for making sure we {todo} before {due}.",
            f"Action for {who} to {todo} this week.",f"{who} agreed to {todo} before {due}.",
            f"{who} must {todo} by {due}.",f"The action to {todo} goes to {who}.",
            f"{who} offered to {todo}.",f"Deadline for {who} to {todo} is {due}.",
        ] if not dev else [f"{who} has to {todo} ahead of {due}.",f"We asked {who} to {todo} by {due}."])
        choice=rng.choice([
            f"We decided to {plan}.",f"Decision to {plan}.",f"The group approved a request to {plan}.",
            f"All members voted in favour of the motion to {plan}.",f"The final choice was to {plan}.",
            f"We agreed to {plan}.",f"The proposal to {plan} was accepted."
        ] if not dev else [f"The plan to {plan} has been approved.",f"Everyone agreed that we should {plan}."])
        neg=rng.choice([f"Could {who} {todo} next time?",f"There was a suggestion to {plan}.",
                        f"{who} finished the job to {todo} yesterday.", f"What if we {plan}?",
                        f"{other} wants to {todo}.",f"{other} proposed that we {plan}.",
                        f"No one has agreed to {todo}.",f"We might {plan} next year.",
                        f"What did we decide about whether to {plan}?"])
        change=f"{who} is taking over from {other} and will {todo} by {due}."
        conflict=f"But the other schedule says {other} has to {todo}."
        disputed=rng.choice(["Neither entry has been confirmed yet.","The team still disagree on who owns this.",
                             "The assignment is in dispute.","This discrepancy has yet to be settled."])
        mode=i%8
        selected=[[choice,action],[action],[],[choice],[action,conflict,disputed],
                  [change],[choice,action,f"{other} will record the outcome."],[]][mode]
        extra=[neg] if mode!=7 else []
        if mode==5:extra.append(f"{other} was the original owner.")
        filler=rng.sample(FILL,rng.randint(1,12-len(selected)-len(extra)))
        lines=filler+extra
        rng.shuffle(lines)
        pos=sorted(rng.sample(range(1,len(lines)+len(selected)+1),len(selected)))
        for k,line in zip(pos,selected):
            lines.insert(k-1,line)
        assert minutes.statements('\n'.join(lines))==lines
        yield dict(id=f'{split}-{i:03d}',lines=lines,gold=pos)


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


if __name__=="__main__":
    for split,n in [("train",192),("dev",32)]:
        path=HERE/(split+".jsonl")
        items=list(rows(split,n))
        if path.exists():assert items==read(path)
        else:path.write_text(''.join(json.dumps(x)+'\n' for x in items))
        print(split,n,digest(path))
