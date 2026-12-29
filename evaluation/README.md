# Replies and meeting notes

## Repeat the calculations

Use Git and Python 3.12 with pip and venv. Run these commands in a terminal on macOS or Linux. If you have already checked out `thesis-v1`, start at the third command in the repository root.

```sh
git clone -b thesis-v1 https://github.com/CoetBoet68/thesis-llm.git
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
