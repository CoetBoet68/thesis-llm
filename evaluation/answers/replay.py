"""Replay in a fresh directory. Leave the packaged evidence untouched."""
import sys, os, argparse, subprocess, shutil
from pathlib import Path
from weights import HERE,digest

def run(name,*args):
    subprocess.run([sys.executable,'-B',str(HERE/name),*map(str,args)],check=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("work",type=Path,help="new working directory")
    parser.add_argument("--fit",action="store_true",help="fit LoRA instead of reusing the supplied GGUF")
    parser.add_argument("--layers",type=int,default=-1 if sys.platform=="darwin" else 0)
    parser.add_argument("--reuse-weights",type=Path,help="existing weights folder")
    parser.add_argument("--adapter", type=Path, help="published workspace.gguf for the original comparison")
    args=parser.parse_args()
    if args.adapter and args.fit:
        parser.error("Choose either --adapter or --fit")
    w=args.work.resolve()
    if w==HERE or HERE/'evidence' in [w,*w.parents]:raise ValueError("Keep the supplied evidence unchanged")
    w.mkdir(parents=True,exist_ok=False)
    os.environ['ANSWER_WORK']=str(w)
    weights=['released','small','medium','scorer']
    if args.fit:weights.append('training')
    if args.reuse_weights:
        prior=args.reuse_weights.resolve(strict=True)
        for key in weights:
            if not (prior/key).is_dir():raise ValueError(f"{key} missing")
        (w/'weights').symlink_to(prior,target_is_directory=True)
    else:
        run('weights.py',*weights)
    if args.fit:
        run('tensors.py','unpack')
        run('train.py')
        run('tensors.py','convert')
    else:
        adapter=args.adapter or HERE/'evidence/workspace.gguf'
        if digest(adapter)!='4d23146d13adc24a32de963236eabc1dc390f0b2786300675a9440b72d97f7d5':
            raise ValueError('Adapter digest mismatch')
        shutil.copyfile(adapter,w/'workspace.gguf')
    for split in ['dev','test']:
        for name in ['released','small','medium','adapted']:
            run('generate.py',name,split,'--layers',args.layers)
        if split=='dev':run('score.py')
    run('similarity.py','--source',w,'--output',w)
    run('audit.py','--source',w,'--export',w)
    print("New results",w/'summary.json')

if __name__=='__main__':main()
