# Vicuna-13B on an A100: dataset to first measured baseline

This workflow runs stock Python `vllm serve` and `vllm bench serve` using a standalone prompt exporter. Assume you already have a Linux GPU allocation with an A100 and a compatible NVIDIA driver.

Run the commands from this repository's root. Both server and client terminals must be on the same allocated GPU node when using `127.0.0.1`. For a lease comparison, use the same vLLM fork checkout for the reference and replay.

## 1. Set up the environment and prepare the dataset

### Install

Use a fresh environment so the serving engine's PyTorch/Transformers dependencies are not mixed with another project. Follow [vLLM's GPU installation instructions](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/) if your driver/CUDA setup requires a particular build.

```bash
python3.12 -m venv .venv-vllm
source .venv-vllm/bin/activate
python -m pip install -r requirements-vllm.txt
python -m pip check

mkdir -p data runs/vicuna-baseline
nvidia-smi > runs/vicuna-baseline/nvidia-smi.txt
python -m pip freeze > runs/vicuna-baseline/environment.txt
```

`requirements-vllm.txt` pins the stock baseline's runtime dependencies for Python
3.12 on Linux x86-64, including vLLM 0.34.0 and CUDA 13.2 PyTorch wheels. It requires
a compatible NVIDIA driver. Use the [fork setup](repository-layout.md) in a separate
environment for scheduler comparisons, including the FCFS reference. The extraction
environment in the predictor guide is separate again: it uses vLLM 0.20.2.

Accept the access conditions on [LMSYS-Chat-1M](https://huggingface.co/datasets/lmsys/lmsys-chat-1m), then authenticate:

```bash
hf auth login
```

### Export fixed prompts

```bash
python scripts/export_vicuna_lmsys.py \
  --output data/vicuna13b-test-any-turn.jsonl \
  --count 1000 \
  --split test \
  --seed 42 \
  --max-context 4096 \
  --output-budget 2048
```

This step only downloads dataset files and tokenizer/configuration files; it does not load the 13B model weights or require GPU inference. Hugging Face streaming reads incrementally and caches the data needed to find the requested number of eligible prompts. It does not require tokenizing all one million conversations first.

The exporter:

1. Uses pinned model and dataset revisions and records the resolved hashes.
2. Reads the Hugging Face `train` split, which contains the LMSYS conversations.
3. Uses a seeded streaming-buffer shuffle, then selects the first eligible unique prompts. This is a reproducible pilot sample, not a uniform random permutation of the entire million-row corpus.
4. Keeps English conversations labeled `vicuna-13b` and accepts any answered user turn. Each prefix includes prior history through the current user turn.
5. Applies FastChat's `vicuna_v1.1` conversation template, also used for Vicuna v1.5. Existing system messages override the template default; otherwise the default Vicuna system message is retained.
6. Tokenizes the formatted prompt, including normal tokenizer special tokens. It filters rather than truncates prompts longer than 2,048 tokens, leaving 2,048 tokens within Vicuna's 4,096-token context.
7. Assigns the entire conversation to a split using the first prompt token hash and seed 42. It keeps the requested `test` split and deduplicates exact prefix tokens.
8. Saves JSONL and provenance/statistics metadata.

`--split test` is our own held-out assignment. It does not refer to an official Hugging Face test split. The split is shared with [predictor training](vicuna-predictor.md). The export seed controls sample order. The client seed controls request selection and arrivals.

### Understand the output format

The file contains one JSON object per line:

```json
{"prompt":"<Vicuna system text> USER: <user question> ASSISTANT:","prompt_id":"<conversation-id>:<message-index>","conversation_id":"<conversation-id>","input_tokens":123,"split":"test","prompt_token_sha256":"..."}
```

The benchmark consumes `prompt`; the other fields retain identity and provenance. `input_tokens` is a measured count, not a requested output length. No historical response length or text is used to set generation length. The metadata file is `data/vicuna13b-test-any-turn.jsonl.meta.json`.

Do not manually insert `<s>` before these prompts: the tokenizer handles BOS. The text ends with `ASSISTANT:`. Earlier replies provide history and the current reply stays out of the prompt. At benchmark time, `--skip-chat-template` prevents applying another chat template to this already formatted text.

Inspect counts without printing raw conversations:

```bash
python - <<'PY'
import json
from pathlib import Path

path = Path("data/vicuna13b-test-any-turn.jsonl")
metadata = json.loads(Path(str(path) + ".meta.json").read_text())
with path.open() as stream:
    rows = [json.loads(line) for line in stream]
assert rows
assert len(rows) == metadata["statistics"]["accepted"]
assert len({row["prompt_token_sha256"] for row in rows}) == len(rows)
assert all(row["split"] == "test" for row in rows)
assert all(row["input_tokens"] + 2048 <= 4096 for row in rows)
assert all(row["prompt"].endswith("ASSISTANT:") for row in rows)
print("Prepared requests:", len(rows))
print("Input token statistics:", metadata["input_tokens"])
print("Filtering statistics:", metadata["statistics"])
PY
```

Keep this file unchanged throughout the first comparison. It is ignored by Git. The export script is self-contained and requires no repository package installation. You can copy just `scripts/export_vicuna_lmsys.py` to the node and run it after installing the listed dependencies. The original Vicuna tokenizer does not ship a Hugging Face chat template, so the exporter uses FastChat's formatter directly.

## 2. Download the pinned weights and start the server

Download exactly the model revision used during export and save its local cache path:

```bash
python - <<'PY'
import json
from pathlib import Path
from huggingface_hub import snapshot_download

metadata = json.loads(Path("data/vicuna13b-test-any-turn.jsonl.meta.json").read_text())
model_path = snapshot_download(
    metadata["model"], revision=metadata["model_revision"]
)
Path("runs/vicuna-baseline/model-path.txt").write_text(model_path + "\n")
print("Model snapshot ready:", model_path)
PY

export MODEL_DIR="$(cat runs/vicuna-baseline/model-path.txt)"

vllm serve "$MODEL_DIR" \
  --tokenizer-mode slow \
  --served-model-name vicuna-13b \
  --host 127.0.0.1 \
  --port 8000 \
  --dtype float16 \
  --tensor-parallel-size 1 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 2048 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --scheduling-policy fcfs \
  --generation-config vllm \
  --no-async-scheduling \
  2>&1 | tee runs/vicuna-baseline/server.log
```

Leave this process running. It loads the weights, allocates KV capacity, and listens on port 8000. These are initial settings, not tuned throughput settings. If a 40 GB A100 cannot complete startup, try `--max-num-seqs 8` and retain the successful configuration for all comparisons. Record the available KV capacity reported by the server.

In a second terminal on the same GPU node, from the same repository directory:

```bash
source .venv-vllm/bin/activate
export MODEL_DIR="$(cat runs/vicuna-baseline/model-path.txt)"
curl --fail http://127.0.0.1:8000/health
```

Wait for a successful health check before benchmarking. The client and server use the same tokenizer snapshot and slow tokenizer mode as the exporter.

## 3. Run the first streaming benchmark

In the client terminal:

```bash
vllm bench serve \
  --backend vllm \
  --base-url http://127.0.0.1:8000 \
  --endpoint /v1/completions \
  --model "$MODEL_DIR" \
  --served-model-name vicuna-13b \
  --tokenizer "$MODEL_DIR" \
  --tokenizer-mode slow \
  --dataset-name custom \
  --dataset-path data/vicuna13b-test-any-turn.jsonl \
  --skip-chat-template \
  --custom-output-len 2048 \
  --metadata output_cap=2048 \
  --num-prompts 200 \
  --no-oversample \
  --seed 42 \
  --request-rate 2 \
  --burstiness 1 \
  --temperature 0 \
  --num-warmups 20 \
  --percentile-metrics ttft,tpot,itl,e2el \
  --metric-percentiles 50,95,99 \
  --save-result \
  --save-detailed \
  --result-dir runs/vicuna-baseline \
  --result-filename fcfs-any-turn-r2-s42-cap2048.json
```

These commands target the pinned client. If a flag is missing, check the active
environment and `vllm bench serve --help` before proceeding. The
[Python benchmark documentation](https://docs.vllm.ai/en/v0.34.0/benchmarking/cli/)
describes custom JSONL inputs and skipping template application;
[CLI arguments](https://docs.vllm.ai/en/v0.34.0/cli/bench/serve/) describe arrival
generation, percentiles, warmups, and detailed output.

What this measures:

- A seeded shuffle selects 200 rows from the saved 1,000-prompt file.
- The client schedules requests using Poisson arrivals averaging two requests/second, without waiting for each earlier response to finish. No client concurrency cap is set in this open-loop pilot.
- The server receives preformatted prompts and generates fresh Vicuna responses.
- Responses stream back; the client measures TTFT, TPOT, ITL, E2E latency, request throughput, and output-token throughput.
- The output budget is 2,048 tokens with normal EOS stopping.

Check successful/failed request counts before interpreting latency. Inspect generated lengths and the fraction reaching the cap. A cap hit flags a potentially censored natural EOS length; the saved benchmark arrays do not distinguish EOS from a length stop at the boundary. The saved result includes generated outputs; keep it local.

Once the pilot succeeds, increase to 1,000 requests and sweep rates around saturation. Keep the prompt file, model, token budget, hardware, server configuration, cache/warmup procedure, and benchmark version fixed. The saved detailed result is the reference for `scripts/run_lease_replay.sh`.

See [output-cap and load sweeps](workload-sweeps.md) for an initial five-point experiment and cap-hit reporting. The sweep checks caps of 512/1,024/2,048 and offered loads of 1/2/4 requests per second.

## Plot the saved benchmark

Use [the standalone plotting script](plotting.md) to visualize the existing result JSON and optional server log. Your command already saves the detailed measurements needed for distributions and request timelines; no new inference run is needed.

