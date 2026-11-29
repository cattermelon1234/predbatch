# Check natural lengths, output caps, and offered load

The completed remote pilot used natural EOS termination, a 512-token ceiling, and two offered requests/second. It did not test a higher ceiling or sweep offered load. The plotting script supports output distributions and cap-hit reporting; these measurements require the actual detailed result JSON, not rounded console statistics.

## Inspect the existing run

Copy the updated `scripts/plot_vllm_results.py` to the node, then run from the repository with the environment active:

```bash
python -m pip install matplotlib
python scripts/plot_vllm_results.py \
  runs/vicuna-baseline/fcfs-r2-s42.json \
  --output-cap 512 \
  --output runs/vicuna-baseline/plots
```

Read `summary.csv` or the printed `length_statistics` for `cap_hit_fraction`; examine `request_details.png` for the output-length histogram. This requires no new inference. A cap hit flags possible truncation, since the saved benchmark arrays do not retain termination reasons. See [measurement definitions](plotting.md).

## Run a small exploratory sweep

Keep the existing Vicuna server running with its original configuration. This uses stock `vllm bench serve`, with no new scheduler or request client. It performs five sequential runs:

| Output cap | Offered requests/second | Purpose |
| --- | --- | --- |
| 512, 1024, 2048 | 2 | Cap sensitivity with the same prompt file and seed |
| 2048 | 1, 2, 4 | Load sensitivity; the 2048/2 run is shared |

Each run has 200 measured requests for an initial check. This is an exploratory grid, not evidence that four requests/second saturates the node. Extend rates if waiting/TTFT do not rise and achieved throughput has not flattened. Use longer runs and repeated arrival seeds for final results.

From the client terminal, with the same environment active:

```bash
export MODEL_DIR="$(cat runs/vicuna-baseline/model-path.txt)"
test -f "${MODEL_DIR:?Set MODEL_DIR first}/config.json"
curl --fail http://127.0.0.1:8000/health
```

Check the whole prompt file against the largest output budget before running. Your reported maximum prompt length was 1,575, so adding 2,048 fits within the server's 4,096-token context. The check below protects against using a different file. Reusing this file also preserves the same workload across caps. The exporter's original `output_budget=512` was a filtering budget; it does not set the generation cap sent by the benchmark client.

Save the following block as a Bash script or paste it into a Bash shell. Stop if either readiness command above fails. Choose a fresh result directory when repeating an experiment.

```bash
set -euo pipefail
export MODEL_DIR="$(cat runs/vicuna-baseline/model-path.txt)"
test -f "${MODEL_DIR:?Set MODEL_DIR first}/config.json"
curl --fail http://127.0.0.1:8000/health

python - <<'PY'
import json
from pathlib import Path

rows = [json.loads(line) for line in Path("data/vicuna13b-test.jsonl").read_text().splitlines() if line.strip()]
assert len(rows) >= 200, "Need at least 200 prompts; oversampling is disabled"
assert all(row["input_tokens"] + 2048 <= 4096 for row in rows), "Prompt plus output budget exceeds context"
print("Validated", len(rows), "prompts; largest input:", max(row["input_tokens"] for row in rows))
PY

RESULT_DIR=runs/vicuna-sweep-s42
mkdir "$RESULT_DIR"
sha256sum data/vicuna13b-test.jsonl > "$RESULT_DIR/dataset.sha256"
python -m pip freeze > "$RESULT_DIR/environment.txt"

for point in 512:2 1024:2 2048:1 2048:2 2048:4; do
  cap="${point%:*}"
  rate="${point#*:}"
  name="fcfs-cap${cap}-r${rate}-s42"
  vllm bench serve \
    --backend vllm \
    --base-url http://127.0.0.1:8000 \
    --endpoint /v1/completions \
    --model "$MODEL_DIR" \
    --served-model-name vicuna-13b \
    --tokenizer "$MODEL_DIR" \
    --dataset-name custom \
    --dataset-path data/vicuna13b-test.jsonl \
    --skip-chat-template \
    --custom-output-len "$cap" \
    --num-prompts 200 --no-oversample --seed 42 \
    --request-rate "$rate" --burstiness 1 --temperature 0 \
    --num-warmups 20 \
    --percentile-metrics ttft,tpot,itl,e2el \
    --metric-percentiles 50,95,99 \
    --metadata "output_cap=$cap" cache_protocol=warm_carryover \
    --save-result --save-detailed \
    --result-dir "$RESULT_DIR" --result-filename "$name.json" \
    2>&1 | tee "$RESULT_DIR/$name.log"
done

python scripts/plot_vllm_results.py "$RESULT_DIR"/fcfs-*.json \
  --output "$RESULT_DIR/plots"
```

Normal EOS stopping remains enabled: do not add `--ignore-eos`. Every request in a run has the same maximum budget, but Vicuna chooses its actual completion length. The LMSYS assistant answers are not used as output targets. The [vLLM 0.34 benchmark flags](https://docs.vllm.ai/en/v0.34.0/cli/bench/serve/) define metadata, Poisson traffic (`--burstiness 1`), and EOS handling.

## Interpret the sweep before comparing schedulers

Inspect failures, cap-hit fractions, output-token throughput, p95 TTFT, p95 E2E, and the server's waiting-request counts together. KV occupancy alone does not establish compute saturation. End-to-end latency naturally grows with longer responses; compare policies at the same cap and offered load. A finite run includes drain time, so its achieved request throughput can be below the offered rate without proving overload.

This first sweep deliberately keeps the server alive. Its prefix cache carries across points, including from your earlier pilot, so it is labeled `warm_carryover`. It is useful for exploration but is not a controlled cache experiment. For final paired scheduler comparisons, restart the server before each point and apply the same warmup procedure, or implement an explicit cache reset/preconditioning protocol; record which protocol was used. Preserve server flags/logs, model revision, dataset checksum, client version, cap, request count, and seed.

The fixed seed makes stock-client sampling reproducible within the pinned version; these commands do not save an exact timestamped arrival trace or guarantee identical realized send times. For strict trace pairing across scheduling policies, save and replay prompt IDs plus arrival offsets as a separate next step. First use this baseline to identify a cap with acceptable censoring and offered loads where contention appears.
