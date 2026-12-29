"""Generate and score the four Qwen variants, including the frozen adapter."""
import argparse
import json
import os
import subprocess
import sys
from checkpoints import HERE, prepare, read, write

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--layers", type=int, default=-1 if sys.platform=="darwin" else 0)
args = prepare(parser)
os.environ["ANSWER_WORK"] = str(args.cache)
source = HERE/"answers"
sys.path.insert(0, str(source))
from weights import verified, fetch

for name in ("released", "small", "medium", "scorer"):
    if not args.offline:
        fetch(name)
    verified(name)
if args.download_only:
    sys.exit(0)

def run(script, *opts, stdout=None):
    subprocess.run([sys.executable, "-B", source/script, *map(str, opts)],
                   stdout=stdout, check=True)

fresh = args.out/"run"
run("replay.py", fresh, "--reuse-weights", args.cache/"weights",
    "--adapter", args.cache/"adapted/workspace.gguf", "--layers", args.layers)
os.environ["ANSWER_WORK"] = str(fresh)
for model in ("released", "adapted"):
    run("challenge.py", model, "--layers", args.layers)
with (fresh/"safety.json").open("x") as f:
    run("audit_safety.py", "--source", fresh, stdout=f)
summary = json.loads((fresh/"summary.json").read_text())["systems"]
changes = {}
for model, result in summary.items():
    path = model+"-test.jsonl"
    new, old = read(fresh/path), read(source/"evidence"/path)
    assert len(new) == 360 and [r["id"] for r in new] == [r["id"] for r in old]
    changes[model] = [r["id"] for r, ref in zip(new, old) if r["text"] != ref["text"]]
    print(model, result["passed"], "of 300, BERTScore F1 %.4f" % result["f1"]["mean"],
          "changed replies including controls:", len(changes[model]))
write(args.out/"differences.json", changes)
