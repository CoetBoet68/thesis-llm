"""Independent authored challenge. No service inference, learning or template reads."""
from pathlib import Path
import random, json, hashlib, datetime, sys

HERE = Path(__file__).resolve().parent
PROJECTS = "Cobbler Arrowroot Daffodil Cinder Ivy Topaz Thistle Copper Lilac Leaf Orchard Quince Finch Alder Terrace Willow".split()
STAFF = "Abel Sonya Ryan Helen Astrid Mason Thea Amara Naomi Jonas Burt Carol Pavel Luca Idris Isha".split()
JOBS = [
    "send the licence key", "reopen the defect", "draft the migration guide", "order a spare battery",
    "write the release notes", "close the supplier account", "add a health check", "publish the test results",
    "review the new design", "record a demo", "book the training room", "change the holiday rota",
    "document the outage", "prepare the handover", "renew the subscription", "update the budget",
]
NOISE = [
    "Only the facilitator was in the boardroom.",
    "Nina joined just after we started.",
    "The lunch break ran slightly over.",
    "Someone reported an echo on the call.",
    "The dashboard came back online last night.",
    "That topic came up at our last retrospective.",
    "I can see the slide, everyone.",
    "Did anybody read the background material?",
    "Can you hear me at the back?",
    "There was no additional business.",
    "The figure on the graph measures peak traffic.",
    "The minutes of the previous meeting were on screen.",
    "Our team finished the patch just before the holidays.",
    "Coffee delivery interrupted the first discussion.",
    "There are two outstanding access requests.",
    "This is the third call of the week.",
    "The backup has already completed.",
    "The room is available for another hour.",
    "We have heard this suggestion before.",
    "The tests looked stable last week.",
    "The original quote included travel.",
    "Here is an earlier version of the blueprint.",
    "The local office was closed over the weekend.",
    "We had difficulty hearing the recording.",
    "The last rehearsal went smoothly.",
    "Thanks to everyone who joined from a different time zone.",
    "The meeting chair took attendance.",
    "We looked at the cost of the old solution.",
    "Our call started a couple of minutes late.",
    "The survey results arrived this morning.",
    "There was feedback from the previous call.",
    "The meeting ran through the regular agenda.",
    "The project is running on its original budget.",
    "The workshop was well attended.",
    "That was a question from the last review.",
    "The agenda also included a budget discussion.",
    "The release candidate passed a full test.",
    "The design group were unavailable to join.",
    "I am sharing my screen now.",
    "The venue has an extra monitor.",
    "Today's session was recorded.",
    "I saw a similar report at the last conference.",
    "Thanks for clarifying.",
    "The build finished an hour ago.",
    "We reviewed some customer messages.",
    "Nobody else had a question.",
    "The team demonstrated a prototype.",
    "We already sent a copy to the group.",
    "The user guide is currently twelve pages.",
    "The support desk closes at six.",
]
KINDS = ('simple','handover','discarded','conflicting','no_commitment','long')


def build():
    rng = random.Random(45044)
    for i, project in enumerate(PROJECTS):
        a,b = STAFF[i],STAFF[(i+7)%16]
        job,j2 = JOBS[i],JOBS[(i+3)%16]
        due = ['Tuesday','next week','18 January','noon tomorrow','the end of May'][i%5]
        for j, kind in enumerate(KINDS):
            group = (i+j)%4
            def pick(*options):
                return options[group]
            action = pick(f"{a} has committed to {job} by {due}.",
                          f"By {due}, {a} will {job}.",
                          f"It falls to {a} to {job} before {due}.",
                          f"{a} volunteered to {job} by {due}.")
            choice = pick(f"The committee voted to postpone {project}.", f"{project} has the go-ahead from the board.",
                          f"We settled on a staged release of {project}.", f"The team signed off on a pilot of {project}.")
            lines = [f"Review of {project}."]
            target = []
            def put(line):
                target.append(len(lines)+1)
                lines.append(line)
            distractors = iter(rng.sample(NOISE, len(NOISE)))
            def add(n):
                lines.extend(next(distractors) for _ in range(n))
            add(rng.randint(0, 3))
            if kind=='simple':
                put(choice)
                add(rng.randint(0,3))
                put(action)
            elif kind=='handover':
                lines.append(f"The outdated rota still lists {b} for this task.")
                add(2)
                put(pick(f"{a} replaces {b} and will {job} by {due}.",
                         f"Correction from the chair, {a} must {job} by {due} instead of {b}.",
                         f"{a} took over from {b} and agreed to {job} by {due}.",
                         f"We reassigned the task from {b} to {a}, who will {job} by {due}."))
            elif kind=='discarded':
                lines.append(f"Could {b} {j2} instead?")
                add(1)
                lines.append(f"We discussed skipping the launch but the idea went nowhere.")
                put(choice)
            elif kind=='conflicting':
                put(action)
                add(rng.randint(1,3))
                put(pick(f"The delivery plan, however, assigns {b} to {job} by {due}.",
                         f"Another entry says {b} must {job} by {due}.",
                         f"The action log names {b} to {job} by {due} instead.",
                         f"The other team say {b} will {job} by {due}."))
                put(pick("The two assignments conflict and need checking.","Ownership remains disputed.",
                         "We have yet to resolve the two entries.","It is unclear which entry is correct."))
            elif kind=='no_commitment':
                lines.append(pick(f"{b} might {job} next year.",f"Would {a} be able to {job} by {due}?",
                                  f"Could {b} {job}?", f"One suggestion was for {a} to {job}."))
                lines.append("There was no decision or assignment.")
            else:
                add(rng.randint(4,10))
                put(choice)
                add(20)
                put(action)
                add(7)
                put(f"{b} will also {j2} after the launch.")
                add(5)
            add(rng.randint(0,2))
            yield dict(id=f'R{i+1:02d}-{kind}',project=project,kind=kind,group=group,lines=lines,gold=target)


def blob(rows):
    return "".join(json.dumps(row,ensure_ascii=False)+"\n" for row in rows).encode()


def save(path,data):
    if path.exists():
        assert path.read_bytes()==data, path
    else:
        path.write_bytes(data)


if __name__=="__main__":
    data=list(build())
    assert len({x["id"] for x in data})==96
    save(HERE/"challenge.jsonl",blob(data))
    manifest={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in ['PROTOCOL.md','challenge.jsonl','freeze.py']}
    print(manifest)
    if len(sys.argv)>1:
        out=Path(sys.argv[1])/"freeze.json"
        if out.exists(): assert json.loads(out.read_text())["hashes"]==manifest
        else:
            out.write_text(json.dumps(dict(hashes=manifest,when=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2)+"\n")
