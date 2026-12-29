# Replies and meeting notes

## Test the models with fresh predictions

With Git and Python 3.12 installed, start in an empty directory on macOS or Linux. Run each line in the same terminal.

```sh
git clone -b thesis-v2 https://github.com/CoetBoet68/thesis-llm.git
cd thesis-llm
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r evaluation/requirements-inference.txt
python -B evaluation/inference.py --out fresh
```

The [inference dependencies](requirements-inference.txt) include the packages used to repeat the calculations. The runner downloads the [model files](https://github.com/CoetBoet68/thesis-llm/releases/tag/thesis-v2) and verifies the [SHA-256 digests](checkpoints.json) before loading them. Use `--download-only` instead of `--out fresh` to prepare the cache. Add `--offline` to a later run to require cached weights. The default cache is `~/.cache/it-assistant/thesis-v2/`. Use a new output directory each time.

This uses the trained Qwen2.5 workspace adapter and the [pinned upstream models](answers/weights.py). Allow about 4.4 GB for model downloads and additional space for the environment. Building llama-cpp-python may require a C++ compiler and CMake. The comparison used Metal on macOS. Append `--layers 0` for CPU generation. The [Qwen licence](answers/evidence/Qwen-LICENSE.txt) applies to the adapted model.

The command runs development selection and generates 300 replies and 60 controls for each of four variants. It then calculates BERTScore from the new texts using RoBERTa, compares them with the supplied records and repeats the additional 256 cases for the released and adapted models. Results are in `fresh/run/summary.json`, `fresh/run/safety.json` and `fresh/differences.json`. Qwen2.5 passed 261 of 300 record checks without the adapter and 286 with it. For the separate training procedure see [REPLAY.md](answers/REPLAY.md).

Differences from the reference run are reported after generation. The stored predictions are never substituted for new model outputs. Hardware and library differences can change predictions. Report the new counts and retain the output directory.

## Repeat the calculations on the saved outputs

Use Git and Python 3.12 with pip and venv. Run these commands in a terminal on macOS or Linux. If you have already checked out `thesis-v2`, start at the third command in the repository root.

```sh
git clone -b thesis-v2 https://github.com/CoetBoet68/thesis-llm.git
cd thesis-llm
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r evaluation/requirements-test.txt
python -B evaluation/reproduce.py
```

[The dependency list](requirements-test.txt) applies to these checks only. After installation the check runs locally on the saved observations. No other repository, provider account, model download or running service is required. The script verifies [the checksums](SHA256SUMS) before scoring. A successful run ends with `All checks passed.` This means the calculations agree with the recorded results. Individual methods may still miss a performance target.

## Check the results

The [answer comparison](answers/README.md) contains the questions, supplied records, references, responses and individual BERTScore values for Table 29. The local check recalculates the proportions and paired comparisons. For Qwen2.5 1.5B, 261 of 300 replies passed the record checks. With the adapter, 286 passed. The extra 60 cases are reported separately.

[Meeting notes](round4/qwen/) include the recorded outputs for the statement selection and safety tests. The `--http` option in the scoring script selects recorded service responses. It makes no network requests.

For a new BERTScore calculation or a separate training and generation run, see [the generation procedure](answers/REPLAY.md) and [additional dependencies](answers/requirements.txt). These optional runs download models and depend on the hardware.
