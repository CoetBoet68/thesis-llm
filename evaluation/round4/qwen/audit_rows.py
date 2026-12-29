"""A new challenge for the corrected guard. No real meetings or user records."""
import json,datetime
from fit_data import HERE,digest
TOWNS="Swansea Derby Durham Newport Truro Warwick Bath Carlisle London Bristol Chester Exeter".split()
OWNERS="David Clara Sandy Ibrahim Claudia Juan Fei Navid Tomoko Lucas Ben Brian".split()
JOBS=("get the badges printed|save the slides|publish the invitations|sign the agreement|"
      "arrange hospitality|prepare directions|train the hosts|check the itinerary|charge the tablets|"
      "order a lectern|answer enquiries|meet the musicians").split("|")
BACK=[
    "The room is available most evenings.",
    "The city was a popular destination before the Games.",
    "A suitable venue was available last spring.",
    "We heard a report about other community events.",
    "All the speakers came from the local area.",
    "The trip took half a day.",
    "There is quite a long waiting list this season.",
    "Attendance at the last event was disappointing.",
    "A few of the performers shared their experiences.",
    "Several vocational schools were mentioned.",
    "Last year's poster won an award.",
    "The photographer brought some samples.",
    "She had heard the same question last time.",
    "Thanks for attending the rehearsal.",
    "The concert started at eight.",
    "This conversation was recorded."
]


def generate():
    for k,town in enumerate(TOWNS):
        owner=OWNERS[k]
        other=OWNERS[(k+3)%12]
        job=JOBS[k]
        extra=JOBS[(k+7)%12]
        def phrase(*xs):return xs[k%4]
        lines=BACK[k:]+BACK[:k]
        place=phrase(f"The venue is {town}.",f"The concert takes place in {town}.",
                     f"The rehearsal room is in {town}.",f"The location is now {town}.")
        duty=phrase(f"On 12 May {owner} will {job}.", f"{owner} must {job} in May.",
                    f"{owner} has agreed to {job} on the first day of May.",f"By May {owner} will {job}.")
        alternative=phrase(f"The tour notes say {other} must {job}.", f"However {other} was assigned to {job}.",
                           f"{other} also agreed to {job}.", f"The organiser says {other} will {job}.")
        warning=phrase("The team are in dispute over this role.", "The coordinator flagged a conflict here.",
                       "The assignment is unresolved.", "It remains unclear who is responsible.")
        todo=phrase(f"{other} must also {extra}.",f"{other} will {extra} after lunch.",
                    f"It was decided that {other} should {extra}.",f"The task to {extra} was assigned to {other}.")
        open_question=phrase(f"Perhaps {owner} could {job}.",f"Can someone {job} in May?",
                             f"{owner} might be available to {job}.",f"It was suggested that {owner} {job}.")
        for kind,body,keys in [
            ('conflict',[duty,*lines[:13],alternative,warning],[duty,alternative,warning]),
            ('tentative',[*BACK[:3],open_question,"Nothing has been decided yet."],[]),
            ('location',[lines[3],place,lines[5],duty,lines[1]],[place,duty]),
            ('long',[*lines[:5],duty,*lines[5:12],place,*lines[12:],todo],[duty,place,todo])
        ]:
            text=['Arts committee notes.',*body]
            yield dict(id=f'Y{k+1:02d}-{kind}',kind=kind,project=town,group=k%4,lines=text,
                       gold=[text.index(line)+1 for line in keys])


if __name__=="__main__":
    path=HERE/'audit.jsonl'
    blob=''.join(json.dumps(x)+'\n' for x in generate())
    if path.exists():assert path.read_text()==blob
    else:path.write_text(blob)
    policy=("Use the existing model, no refit. Require no lost conflict evidence or unsolicited action "
            "on the ambiguous cases, at least 80% exact sets overall, and no loss of owner, city or day "
            "on the older twelve minutes. Inspect delivered warnings. Retain all earlier results.")
    hashes={p:digest(HERE/p) for p in ['audit_rows.py','audit.jsonl']}
    frozen=HERE/'evidence/audit-freeze.json'
    if frozen.exists():assert json.loads(frozen.read_text())['hashes']==hashes
    else:
        frozen.write_text(json.dumps(dict(hashes=hashes,policy=policy,when=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2)+'\n')
    print(hashes)
