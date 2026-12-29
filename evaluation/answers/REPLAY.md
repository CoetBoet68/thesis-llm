# Reproducing the workspace answer comparison

Use the directory containing this file. The examples, prompts, answer texts and metric inputs are supplied. No cluster, provider account, network tunnel, private key or access to a real meeting is needed.

## Inspect the saved results

Python 3.12 and NumPy suffice for an offline check. The commands below work on macOS and Linux. If a Python environment containing NumPy is already active, skip its creation. Keep all environments, downloads and new outputs outside this directory.

```sh
WORKDIR=$(mktemp -d)
python3.12 -m venv "$WORKDIR/venv"
. "$WORKDIR/venv/bin/activate"
python -m pip install numpy==2.5.5
python -B verify.py
python -B audit.py
python -B audit_safety.py
```

[verify.py](verify.py) checks the stored digests, regenerates the data in memory and reconstructs the statistics using the recorded responses and BERTScore precision, recall and F1. The checks include stale metric files, duplicated test inputs, corrupted answers and group pairing. The statistical replay uses saved embedding scores. The next command recomputes those scores from text. The [overlap record](evidence/overlap.json) documents the separate comparison with historical files. Those earlier training runs are outside this check.

## Recompute BERTScore

The command below needs a public download of the scorer, about 1.42 GB. Install the packages in a fresh virtual environment. For an offline analysis with cached weights set ANSWER_WORK to a writable scratch directory with a weights/scorer subdirectory and skip the download. The pinned encoder has an unused, newly initialised pooler. BERTScore uses token states from layer 17, excluding pooler output. A pooler warning is expected.

```sh
python -m pip install torch==2.10.0 transformers==4.57.6 bert-score==0.3.13 requests==2.34.2
export ANSWER_WORK="$WORKDIR/semantic"
python -B weights.py scorer
python -B similarity.py --device cpu
python -B audit.py --similarity "$ANSWER_WORK" --export "$WORKDIR/semantic-check"
```

The raw scores use a single reference per response. The alternate baseline comes from the English roberta-large.tsv supplied with bert-score 0.3.13. Unrescaled F1 is the primary measure. Subtract 0.83122575 and divide by 1 minus that value to obtain the alternate score. The mismatch check shifts references by ten rows, retaining the same source and task in the next project. Record IDs change, but a short status or count can recur. This is a sensitivity check, not a set of independently verified false answers.

## Repeat generation or training

[weights.py](weights.py) pins the public repositories, revisions, file names and SHA-256 digests of all model weights. The usual replay needs roughly 4.36 GB of model downloads. A full retrain also needs the 3.09 GB Qwen training checkpoint, about 3.5 GB for decoded tensors and sufficient RAM. Allow at least 20 GB free for the full setup. A C++ compiler and CMake may be required to build llama-cpp-python. The package uses its installed backend. Apple Silicon used Metal during the main comparison and four CPU threads during the follow-up. On other platforms use `--layers 0` for a CPU-only replay. Generation speed varies with hardware and background activity.

```sh
python -m pip install -r requirements.txt
python -B replay.py "$WORKDIR/repeat" --fit
export ANSWER_WORK="$WORKDIR/repeat"
python -B challenge.py released
python -B challenge.py adapted
python -B audit_safety.py --source "$ANSWER_WORK"
```

This checkout includes the training examples, recorded output and frozen hashes. The command above refits the adapter before generating answers. For the original model terms see [Qwen-LICENSE.txt](evidence/Qwen-LICENSE.txt).

The training code uses PyTorch MPS on a compatible Mac and defaults to CPU otherwise. To force the CPU set ANSWER_DEVICE=cpu. The reproduction scripts retain the original input split, sample order and per-call seeds. Different kernels and hardware can change the weights and generated wording. The confirmatory comparison pins the exact adapter from the main study. It refuses to test a different adapter as if it were the same one. Compare a retrained checkpoint separately.

The replay stages are weights.py, tensors.py unpack, train.py, tensors.py convert, generate.py with dev, score.py, generate.py with test, similarity.py and audit.py. The optional unpack, fit and conversion stages are skipped when the recorded adapter is used. Each new comparison creates its own selection record. The original creation commands in cases.py and challenge.py lock are for provenance and reject an existing data folder. Do not run them over the evidence.

## Source and runtime

The service prompt and decoding function in [workspace_prompt.py](workspace_prompt.py) are copied without changes from thesis-llm revision 32e8805dfad2a95567fa7f708342144ee8967ddd. The record shapes correspond to thesis-fe revision 123ac845a2e267f441380bb71b93ed199ad82878. The prompt path is workspace_assist. There is no model-generated callback to any service in this experiment.

The comparing process was CPython 3.12 on an Apple M5 Pro, 64 GiB of unified memory. The [package versions](requirements.txt) list the direct dependencies used across the fitting, GGUF inference and scoring environments. The local timing and peak process RSS in the logs are descriptive. They include different background workloads. They do not measure Linux server latency, total GPU memory or the resident set of the production process holding three model contexts.
