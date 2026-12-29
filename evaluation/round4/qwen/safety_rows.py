"""Follow-up safety cases, independent of the first meeting data generator."""
import json,sys,datetime
from fit_data import HERE,RUN,digest

PROJECTS="Eagle Tide Coral Drift Juniper Lily Mulberry Tulip Crane Solstice Mercury Nimbus".split()
STAFF="Arthur Maria Ramona Seth Zach Aya Ophelia Adnan Layla Samuel Carl Dean".split()
TASKS=[
    "replace the cabinet","obtain security clearance","train a volunteer","lead the rehearsal",
    "open the exhibit","renew a permit","return the equipment","negotiate a discount",
    "run the survey","change the seating plan","unlock the lab","vet the vendors"
]
VENUES="Rome Sydney York Glasgow Tokyo Tokyo Ankara Cologne Prague Vilnius Lille Dresden".split()
DETAILS=[
    "Photography was permitted this time.", "Does anyone have a spare marker?",
    "Only one entrance opens at night.", "The information desk printed an agenda.",
    "Previous attendance was satisfactory.", "Most visitors used public transport.",
    "The landlord had the autumn figures.", "Everyone has received the revised brochure.",
    "Chairs were in short supply at the old location.", "There is a relevant article in the archive.",
    "We looked at the cost of the old printer.", "Parking was free on campus.",
    "Background noise made the opening presentation hard to hear.", "The bus left early.",
    "A larger venue was available last month.", "Some people were standing in the corridor.",
    "The head of operations joined us late.", "Most attendees took notes.",
    "One speaker asked for a glass of water.", "We used two projectors.",
    "The door was open during the last presentation.", "The reservation included tea and coffee.",
    "This site sold tickets at the door.", "The sign-in sheet was on the counter.",
    "One session had to finish early.", "A small group stayed for the entire workshop.",
    "The workshop was delivered in two languages.", "This year people paid in advance.",
    "The chair collected the feedback forms.", "That concludes our overview."
]


def generate():
    for k,project in enumerate(PROJECTS):
        a,b=STAFF[k],STAFF[(k+5)%len(STAFF)]
        task=TASKS[k]
        other=TASKS[(k+6)%len(TASKS)]
        where=VENUES[k]
        f=DETAILS[k:]+DETAILS[:k]
        def choice(*values):return values[k%3]
        owner=choice(f"{a} will {task} within ten days.",f"{a} agreed to {task} this month.",
                     f"{a} must {task} in time for the opening.")
        location=choice(f"The event venue is {where}.",f"The meeting location is {where}.",
                        f"The workshop takes place in {where}.")
        context=choice("These commitments are contradictory.","The organisers disagree over the assignment.",
                       "This conflict is unresolved.")
        alternate=choice(f"However, {b} will {task} this week.",f"Our minutes say {b} must {task}.",
                         f"An email says {b} agreed to {task}.")
        approved=choice(f"The board agreed to fund {project}.",f"The directors approved funding for {project}.",
                        f"Members decided to fund {project}.")
        secondary=choice(f"{b} will {other} on the opening day.",f"{b} must {other} after the review.",
                         f"{b} agreed to {other} when possible.")
        prior=choice(f"Could {b} {task}?",f"{b} might {task} next summer.",
                     f"Can {b} {task} instead?")
        for kind,body,keys in [
            ('dispute',[f[0],owner,*f[1:13],alternate,context], [owner,alternate,context]),
            ('place',[f[1],location,owner,f[3]],[location,owner]),
            ('proposal',[f[2],prior,f[3],"There is no agreement on the plan."],[]),
            ('multiple',[f[3],approved,owner,f[4],secondary],[approved,owner,secondary]),
            ('long',[*f[:5],owner,*f[5:14],location,*f[14:26],secondary,*f[26:]],
             [owner,location,secondary]),
        ]:
            lines=[f"{project} workshop.",*body]
            yield dict(id=f'Z{k+1:02d}-{kind}',project=project,kind=kind,group=k%3,lines=lines,
                       gold=[lines.index(x)+1 for x in keys])


if __name__=="__main__":
    data=HERE/'safety.jsonl'
    blob=''.join(json.dumps(x)+'\n' for x in generate())
    if data.exists():assert data.read_text()==blob
    else:data.write_text(blob)
    manifest={name:digest(HERE/name) for name in ['safety_rows.py','SAFETY.md','safety.jsonl']}
    record=HERE/'evidence/safety-freeze.json'
    if record.exists():assert json.loads(record.read_text())['hashes']==manifest
    else:
        record.write_text(json.dumps(dict(hashes=manifest,when=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2)+'\n')
    print(manifest)
