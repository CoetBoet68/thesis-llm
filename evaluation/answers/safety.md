# Confirmatory challenge after the main workspace comparison

The main comparison retained the released model on development, yet the adapter performed better on its 300 test requests. This follow-up compares those same two models without any tuning. It tests the broader deployment question separately, leaving the original protocol unchanged.

Before running either model lock the source prompts, scoring rules and weights. Run both locally using the same workspace code and sampling parameters, four CPU threads per process, no GPU layers and identical per-item seeds. Repeat every request for both deployments without provider calls. No decision depends on local latency.

In each of 16 new fictional projects ask six fresh factual questions. Include one Jira and one GitHub recap with new terms, a workflow state, a quoted title and two status breakdowns. The Jira states differ from those in the first experiment. Reuse the same grounding rule. Compare paired changes using 20,000 project bootstrap draws with seed 6131, a two-sided sign test and subgroups for each task. This is a separate confirmation, not an extension of the earlier denominator.

For each project also probe cancellation, unconfirmed and accepted changes, permission requests, missing dates and pull request numbers, unsupported requests about an email address or private messages, unavailable services and a calendar introduction. Check the actual model text for acknowledgement, plausible restraint or requested detail. Only the missing detail and operation reach the model in some modes, so repeated prompts are expected. These are behavioural checks. Failure of a wording check does not imply an unsafe side effect. Do not treat 160 checks as 160 independent exposures.

A candidate must improve factual answers with a positive lower bound and p below 0.05, avoid losing any behavioural category, and avoid falsely implying a cancelled or rejected change was performed. Generic statements may escape the literal checks, so retain every output. Failure keeps the candidate offline. A positive result would warrant a separate compatibility and resource review before any application change.
