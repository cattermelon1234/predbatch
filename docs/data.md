# Data and artifact formats

Historical design reference: the simulator and its catalog/trace APIs have been temporarily removed. These formats document the previous implementation. See the current [benchmark workload](vicuna-vllm.md) and [predictor dataset](vicuna-predictor.md) guides.

## Catalog

The SQLite `prompts` table indexes prompt ID, split, conversation ID, token hash, and a JSON payload. Use `Catalog` rather than relying on private SQL fields. `metadata` records schema version and preparation/generation provenance.

Local tokenized JSONL input:

```json
{"prompt_id":"p0","prompt_token_ids":[1,2,3],"output_token_ids":[4,5],"output_length":2,"output_length_source":"provided"}
```

`output_token_ids` is optional if `output_length` is provided. A length must be positive; empty historical responses are excluded. No future output tokens are exposed to ordinary scheduling policies. The simulator uses known lengths only to determine when service completes, while oracle policies explicitly use them for ordering.

Raw conversation input follows LMSYS `conversation` format, or a `messages` array:

```json
{"conversation_id":"c0","conversation":[{"role":"user","content":"Hello"},{"role":"assistant","content":"Hi!"}]}
```

Raw input needs a tokenizer with a chat template. Only the first assistant reply is selected; its content is excluded from the model input. Exact input-token duplicates are removed globally. Split assignment hashes the prompt tokens and seed, so duplicated first-turn prompts share a split. First-turn-only preparation gives one selected example per conversation. Generated-prefix checkpoints inherit that example's split. Near-duplicate or semantic deduplication is not implemented.

Output length sources distinguish historical, provided, synthetic, and target-generated labels. Historical responses exclude any EOS not present in the text. The target collector counts all sampled tokens, including its terminal EOS. Keep these conventions separate in reports.

## Arrival trace

```json
{"request_id":"r00000000","arrival_time_s":0.037,"prompt_id":"p0"}
```

Times are nonnegative seconds relative to experiment start; request IDs must be unique. The simulator sorts by `(arrival_time_s, request_id)`. Equal timestamps are allowed. A generated trace sidecar records rate, burstiness, prompt-selection settings, split, seed, pool size, and file hashes. Reuse the exact trace for paired policy comparisons.

## Hidden-state checkpoints

`collect` writes:

```text
collection/
  catalog.sqlite      target-generated outputs and inherited splits
  features.sqlite     sampled hidden-state vectors and remaining-length labels
  collection.json     model, revisions, layers, counting conventions, completion flag
```

The feature database stores little-endian float32 vectors. At checkpoint `t`, the forward pass has processed the complete prompt plus `t` output tokens, and its final position predicts output token `t+1`. The training label is `L - t`, where L is the eventual served output count. Vectors include the selected layers' final-position states and two observable log length features. No states from future positions are included.

After this forward pass, a serving engine normally emits output token `t+1` before receiving the head result. Replay therefore reveals checkpoint `t` only when at least `t+1` output tokens have been emitted. For predicted SRTF, an estimate made at checkpoint `t` is decremented by `emitted - t` to estimate work still remaining. Estimated remaining work is floored at one for an unfinished request. This alignment also accounts for the first output token produced by prefill.

The collector uses greedy argmax and the model's configured EOS token IDs. It does not implement arbitrary stop strings, stochastic sampling, repetition penalties, or special reasoning parsers. A response reaching `max_output` has an exact capped served-length label and a censored natural EOS length. Do not train an uncensored EOS-time model on these capped labels.

Incomplete collections retain `complete: false`; training refuses them. Re-run into a new output directory after correcting the issue. Collection is not resumable yet. Artifacts are committed per prompt but a full run must complete before training.

## Prediction replay

```json
{"prompt_id":"p0","generated_tokens":0,"remaining_tokens":128.5}
{"prompt_id":"p0","generated_tokens":32,"remaining_tokens":95.1}
```

Each `(prompt_id, generated_tokens)` pair must be unique. Estimates must be finite and nonnegative. `predicted-sjf` uses checkpoint zero. `predicted-srtf` uses the latest available checkpoint. Requests without a usable estimate use the documented FCFS fallback, and absent prompt coverage is counted. Use `--predictions` with learned policies; it is required to prevent an accidentally prediction-free experiment.

Replay repeats the same stored greedy outcome and predictions if a prompt is requested again. Stochastic multi-outcome experiments need a future sample/rollout identifier in addition to prompt ID.

## Storage and privacy

The catalog is indexed and disk-backed; token sequences for unused prompts are not loaded by the simulator. Arrival traces and referenced request states remain in memory. Split ID lists use memory proportional to the number of prompts but not their token contents. Large checkpoint vectors are stored on disk and fetched in training minibatches.

`data/`, `runs/`, checkpoints, SQLite/Parquet files, and model weights are ignored by Git. Keep actual LMSYS content and derived activations local; review dataset terms before sharing any derived artifacts. The committed examples contain invented numeric tokens only.

