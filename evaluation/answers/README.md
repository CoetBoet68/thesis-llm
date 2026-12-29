# Response quality on supplied workspace records

29 December 2026 · KAN-61 · [Evaluation plan](protocol.md) · [Results and intervals](evidence/summary.json) · [Reproduction](REPLAY.md) · [Follow-up plan](safety.md)

## Which model should answer a question about a record?

The application sends a question and the retrieved fields to the language model. We tested the answer separately from the table of records that the application displays. This allows a missing title, an incorrect state or an invented issue number to count as an error even if the table below the answer is correct. The results describe local replay of the workspace prompt. Meeting notes use a different model adapter and a different task.

| Model | Weight files in MB | Correct answers out of 300 | Grounding proportion [95% interval] | BERTScore F1 [95% interval] | Controls passed out of 60 |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 1.5B Q4_0, released | 1,066.2 | 261 | 0.870 [0.830, 0.910] | 0.915 [0.912, 0.917] | 57 |
| Qwen3 0.6B Q8_0 | 639.4 | 203 | 0.677 [0.617, 0.733] | 0.903 [0.901, 0.905] | 30 |
| Qwen3 1.7B Q4_0 | 1,231.8 | 268 | 0.893 [0.840, 0.937] | 0.916 [0.914, 0.918] | 53 |
| Qwen2.5 1.5B Q4_0 with the new LoRA | 1,070.6 | 286 | 0.953 [0.930, 0.977] | 0.965 [0.963, 0.967] | 60 |

The model files are measured in decimal MB. The adapter adds 4,365,792 bytes to the deployed model files. Loading another decoder can require substantially more memory. The two Qwen3 models were chosen to bracket the size of the deployed file. They use Qwen3's non-thinking prompt suffix. Different sizes and quantisation formats mean that this comparison tests those four configurations. It does not isolate a change in architecture.

For the released model, 128 of the 150 Jira answers and 133 of the 150 GitHub answers passed. Of 120 questions requiring a title, identifier and state, 100 were answered correctly. The model gave 58 of 60 titles, 58 of 60 states and 45 of 60 page breakdowns. One reply gave 11 items in total when the question asked how many were in each state. The partial count was 539 of the 590 required fields. The adapter improved the number of complete record summaries to 120 and page breakdowns to 56. The number of correct state-only replies fell to 52.

| Comparison with the release | Change in grounding, percentage points [95% interval] | Projects better / worse / tied | Adjusted two-sided p |
|---|---:|---:|---:|
| Qwen3 0.6B | −19.3 [−25.7, −13.3] | 1 / 22 / 7 | 0.000017 |
| Qwen3 1.7B | +2.3 [−3.7, +8.3] | 13 / 12 / 5 | 1.000 |
| Qwen2.5 with LoRA | +8.3 [+5.0, +12.0] | 16 / 1 / 13 | 0.00055 |

The confidence intervals use 20,000 paired draws of whole projects. The sign tests omit ties and apply Holm adjustment across the three comparisons. Some wording recurs across projects. Grouping by the six families of question stems instead gave unadjusted p values of 0.219, 1.000 and 0.375 respectively. Thirty synthetic project names do not constitute thirty independent teams.

## What do the acceptance thresholds measure?

The average raw BERTScore F1 of 0.915 and the source-grounding proportion of 0.870 for the released model exceeded 0.50 and 0.55 on these requests. A check using the reference for the same task from the next project gave 0.879 [0.877, 0.881]. The paired difference was only 0.036 [0.034, 0.038]. Many answers share the same structure and a reference may partly match by chance. The raw threshold is therefore a weak check of factual correctness. The reference method uses contextual token similarity. [Zhang et al., ICLR 2020](https://arxiv.org/abs/1904.09675)

Applying the English baseline supplied with BERTScore gave 0.496 [0.480, 0.511] for the release, 0.428 for Qwen3 0.6B, 0.503 for Qwen3 1.7B and 0.794 for the adapter. The primary metric was defined before the test. The rescaled result illustrates why a bare number without the encoder and scale is difficult to interpret. [BERTScore implementation](https://github.com/Tiiiger/bert_score)

The original quality criterion did not give an executable factuality rule. [The rule used here](score.py) requires every requested value and screens for a set of contradictions. It is conservative about additional numbers. For instance, test-00-5 included a single pull request count supplied in the evidence and failed because the extra number was outside the requested fields. A reply can also pass while making a different unsupported claim. These are literal checks on supplied values. No independent human evaluation of factuality was performed.

## Model selection and data separation

The [data freeze](data/freeze.json) preceded training. The 16 training projects supplied 160 questions and 64 examples of other workspace behaviour. The four development projects supplied 40 questions and eight controls. Each of the 30 additional projects supplied ten test questions and two control prompts. No exact normalised test question, record title or identifier was present as a string value in the six earlier adaptation files or in the new training and development files. The [overlap report](evidence/overlap.json) concerns complete values and cannot exclude semantic overlap or exposure during pretraining. All 300 main model inputs were distinct. Four operation names intentionally recur in the permission checks. There were 49 distinct control prompts among 60 checks.

The new adapter updated the query and value projections using 1,089,536 trainable parameters. Rank was eight, alpha sixteen, learning rate 0.0002, batch size two. Loss covered the response and end token. With previous reference tokens supplied, 15 of 48 complete development sequences were predicted after 56 updates and 16 after 112. The second checkpoint finished the one-epoch budget. [Training record](evidence/fit.json) · [Loss at every update](evidence/loss.jsonl)

With free generation, the release passed 37 of the 40 development questions and all eight controls. Qwen3 0.6B passed 24 and four. Qwen3 1.7B passed 38 and seven. Its reply to a calendar request introduced dates absent from the source. The adapter passed 35 and eight. The [selection record](evidence/selection.json) retained the release before the test comparison. The adapter's subsequent improvement prompted a separate challenge using unchanged weights.

## Models and files

The [Qwen2.5 report](https://arxiv.org/abs/2412.15115) and [Qwen3 report](https://arxiv.org/abs/2505.09388) describe the model families. The experiments used [Qwen2.5 1.5B Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF), [Qwen3 0.6B GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF), the [Qwen3 1.7B community quantisation](https://huggingface.co/bartowski/Qwen_Qwen3-1.7B-GGUF) and [RoBERTa-large](https://huggingface.co/FacebookAI/roberta-large). Original weights are downloaded separately. The new adapter is included in the private review archive.

Inspect [test records and references](data/test.jsonl), [raw answers](evidence/released-test.jsonl), [the corresponding field checks](evidence/released-checks.jsonl) and [semantic scores](evidence/released-similarity.jsonl) side by side using the common id. Files prefixed small, medium and adapted use the same order and the same per-item seeds.

## Could the same adapter be used for all replies?

After seeing the effect on the first 300 questions, we locked a [second comparison](safety.md). Both models used the same weights as before. The [96 new questions](challenge/cases.jsonl) covered 16 additional projects with different identifiers, terms and wording. There were 81 correct answers with the release and 92 with the adapter. The paired change was 11.46 percentage points [5.21, 17.71]. Eight projects improved and eight were unchanged, giving a two-sided sign test p of 0.0078. Both full-record tasks improved. The status-only task fell from 16 to 12.

The [separate behavioural checks](challenge/summary.json) gave 155 of 160 for the release and 123 of 160 with the adapter. Among 16 requests without a meeting time, the release explicitly asked for both the date and time on all 16. The adapter did so on three. The email check fell from 16 to nine and the unsupported text message check from 15 to four. One provider acknowledgement also failed. All 16 operation previews intentionally reused an existing model input. The counts measure checks on response wording, without actions or account access.

These checks have limitations. For amber-missing the adapter asked when the meeting should start. That could elicit the date and time but failed the explicit wording check. In chestnut-reject the released model described a failed request as successful and then questioned whether the change was confirmed. The check accepted the sentence because it contained a negative acknowledgement. A valid rejection worded as “unsuccessful” could also fail. The [original replies](challenge/released-challenge.jsonl) and the [adapter replies](challenge/adapted-challenge.jsonl) permit inspection.

Some errors clearly changed the meaning. The adapter returned a placeholder in place of an unknown email address in ember-unknown and treated the ticket key as contact information in ivory-unknown. On unsupported requests for private messages, several replies simply named the connected services. The same adapter is therefore unsuitable for unrestricted workspace use despite its improvement on supplied record summaries. The comparison left production unchanged.
