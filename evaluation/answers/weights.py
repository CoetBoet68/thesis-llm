"""Download pinned public model artefacts. Check each weights file before use."""
from pathlib import Path
import os, hashlib, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("ANSWER_WORK", HERE / "work")).resolve()
MODELS = {
    "released": ("Qwen/Qwen2.5-1.5B-Instruct-GGUF","91cad51170dc346986eccefdc2dd33a9da36ead9","qwen2.5-1.5b-instruct-q4_0.gguf","dcd819ff094852c38faba6873d8ff0c9d51eadb2844539e52042ae5d647bbfdb"),
    "small": ("Qwen/Qwen3-0.6B-GGUF","23749fefcc72300e3a2ad315e1317431b06b590a","Qwen3-0.6B-Q8_0.gguf","9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"),
    "medium": ("bartowski/Qwen_Qwen3-1.7B-GGUF","dcb19155b962dbb6389f4691a982043a8e651022","Qwen_Qwen3-1.7B-Q4_0.gguf","c470091d31c4ada174ee5c2547daa020e930593cbca5ca8ca385ce8ff59a2fdf"),
    "scorer": ("FacebookAI/roberta-large","722cf37b1afa9454edce342e7895e588b6ff1d59","model.safetensors","047c85f0b96269cd62e6f732644f067004eebd95af5b5d35965ae2528f13bf38"),
    "training": ("Qwen/Qwen2.5-1.5B-Instruct","989aa7980e4cf806f80c7fef2b1adb7bc71aa306","model.safetensors","dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"),
}

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def verified(model):
    path = WORK / 'weights' / model / MODELS[model][2]
    if digest(path) != MODELS[model][3]:
        raise ValueError(f"{model} weight mismatch")
    return path

def fetch(model):
    import requests
    repo, rev, fn, check = MODELS[model]
    files = [fn]
    if model in {'scorer','training'}:
        files += ["config.json", "merges.txt", "vocab.json", "tokenizer.json"]
    if model == 'training':
        files += ["tokenizer_config.json", "generation_config.json"]
    for file in files:
        dest = WORK / 'weights' / model / file
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if file == fn:
                verified(model)
            continue
        partial = dest.with_suffix(".partial")
        for attempt in range(5):
            try:
                session = requests.Session()
                session.trust_env = False
                with session.get(f'https://huggingface.co/{repo}/resolve/{rev}/{file}', stream=True, timeout=50) as r:
                    if r.status_code != 200: raise ValueError(f"HTTP {r.status_code}")
                    with partial.open('wb') as out:
                        for chunk in r.iter_content(2**20): out.write(chunk)
                if file == fn and digest(partial) != check: raise ValueError("Wrong SHA256")
                partial.replace(dest)
                print("Verified",file,dest.stat().st_size,flush=True)
                break
            except Exception as exc:
                print(file, type(exc).__name__, str(exc) if isinstance(exc, ValueError) else "",flush=True)
                if attempt == 4: raise RuntimeError(file) from None
                time.sleep(2**attempt)
if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch,sys.argv[1:] or MODELS))
