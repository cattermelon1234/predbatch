#!/usr/bin/env bash
# Run the serving evaluations for one configuration, one after another, and
# draw the charts. Meant for tmux: it keeps going if one evaluation fails,
# logs everything, and stops if the checkout changes underneath it.
#
#   bash serving_tests/run_suite.sh CONFIG [EVAL ...]
#
# CONFIG:
#   fork-fcfs      the fork (.venv), vLLM's default FCFS scheduler. Run this
#                  first: its natural_lengths run is the lease-oracle reference.
#   stock          stock vLLM (STOCK_VENV), FCFS, tagged stock034
#   lease-mlp      the fork, LengthAwareScheduler with the trained MLP
#   lease-oracle   the fork, LengthAwareScheduler with true lengths
#                  (ORACLE_ACCURACY, default 1.0)
#
# EVAL (default: all, in this order): closed_batch queue_overhead
#   natural_lengths slo_capacity output_lengths starvation
#   prompt_lengths_uniform prompt_lengths_varied
#
# Environment overrides:
#   FORK_VENV        default .venv (built by scripts/setup_node.sh)
#   STOCK_VENV       default /lambda/nfs/ese6800/.venv-vllm
#   STOCK_TAG        default stock034
#   LEASE_ITERS      lease length for lease-* configs (default: the scripts' 8)
#   ORACLE_ACCURACY  lease-oracle only (default 1.0)
#   ORACLE_FROM      lease-oracle reference (default: the fork-fcfs
#                    natural_lengths run at 3 req/s)
#
# Example, in tmux:
#   tmux new -s evals
#   bash serving_tests/run_suite.sh fork-fcfs
#   (Ctrl-b d to detach; tmux attach -t evals to come back)
#
# See docs/serving-tests.md.
set -uo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$PROJECT_ROOT"

ALL_EVALS=(closed_batch queue_overhead natural_lengths slo_capacity output_lengths
  starvation prompt_lengths_uniform prompt_lengths_varied)
CONFIG="${1:-}"
shift || true
EVALS=("$@")
((${#EVALS[@]})) || EVALS=("${ALL_EVALS[@]}")

FORK_VENV="${FORK_VENV:-$PROJECT_ROOT/.venv}"
STOCK_VENV="${STOCK_VENV:-/lambda/nfs/ese6800/.venv-vllm}"
STOCK_TAG="${STOCK_TAG:-stock034}"
ORACLE_ACCURACY="${ORACLE_ACCURACY:-1.0}"
ORACLE_FROM="${ORACLE_FROM:-runs/natural-lengths/natural-lengths-r3-sync.json}"
LEASE=()
[[ -n "${LEASE_ITERS:-}" ]] && LEASE=(--lease-iters "$LEASE_ITERS")

case "$CONFIG" in
  fork-fcfs) VENV="$FORK_VENV"; FLAGS=(--sync --tokenizer-mode slow) ;;
  stock) VENV="$STOCK_VENV"; FLAGS=(--sync --tag "$STOCK_TAG" --step-timing-hook) ;;
  lease-mlp)
    VENV="$FORK_VENV"
    FLAGS=(--sync --tokenizer-mode slow --sched lease-mlp ${LEASE[@]+"${LEASE[@]}"})
    ;;
  lease-oracle)
    VENV="$FORK_VENV"
    FLAGS=(--sync --sched lease-oracle --oracle-accuracy "$ORACLE_ACCURACY" ${LEASE[@]+"${LEASE[@]}"})
    ;;
  *)
    sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
for eval in "${EVALS[@]}"; do
  [[ " ${ALL_EVALS[*]} " == *" $eval "* ]] || { echo "unknown eval: $eval" >&2; exit 2; }
done

# Activate the venv and check that its vllm is the one on PATH and can start.
if [[ ! -f "$VENV/bin/activate" ]]; then
  echo "no venv at $VENV (see docs/lambda-node.md)" >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
found="$(command -v vllm || true)"
if [[ -z "$found" || "$(realpath "$found")" != "$(realpath "$VENV/bin/vllm")" ]] ||
   ! "$VENV/bin/python" -V >/dev/null 2>&1; then
  echo "$VENV does not provide a working vllm (stale venv? see docs/lambda-node.md)" >&2
  exit 1
fi

mkdir -p runs
label="$CONFIG"
[[ "$CONFIG" == lease-oracle ]] && label+="-acc$ORACLE_ACCURACY"
LOG="runs/suite-$label-$(date +%Y%m%d-%H%M%S).log"
START_COMMIT="$(git rev-parse HEAD)"
exec > >(tee -a "$LOG") 2>&1
echo "suite $CONFIG on $(git rev-parse --short HEAD) ($(git branch --show-current)), venv $VENV"
echo "vllm $(cd /tmp && vllm --version 2>/dev/null | tail -1); evals: ${EVALS[*]}"
echo "log: $LOG"

failed=()
done_ok=()
for eval in "${EVALS[@]}"; do
  # Switching branches mid-run would change both the scripts and the fork's code.
  if [[ "$(git rev-parse HEAD)" != "$START_COMMIT" || ! -d serving_tests ]]; then
    echo "the checkout changed since the suite started; stopping before $eval" >&2
    failed+=("$eval (not run: checkout changed)")
    break
  fi
  case "$eval" in
    closed_batch)
      [[ "$CONFIG" == lease-oracle ]] && { echo "skip closed_batch: no oracle for natural EOS"; continue; }
      cmd=(python serving_tests/closed_batch.py "${FLAGS[@]}") ;;
    queue_overhead) cmd=(python serving_tests/queue_overhead.py "${FLAGS[@]}") ;;
    natural_lengths | slo_capacity)
      cmd=(python "serving_tests/$eval.py" "${FLAGS[@]}")
      if [[ "$CONFIG" == lease-oracle ]]; then
        if [[ ! -f "$ORACLE_FROM" ]]; then
          echo "skip $eval: missing oracle reference $ORACLE_FROM (run fork-fcfs natural_lengths first)"
          failed+=("$eval (no oracle reference)")
          continue
        fi
        cmd+=(--oracle-from "$ORACLE_FROM")
      fi
      ;;
    output_lengths | starvation) cmd=(python "serving_tests/$eval.py" "${FLAGS[@]}") ;;
    prompt_lengths_uniform) cmd=(python serving_tests/prompt_lengths.py --prompts uniform "${FLAGS[@]}") ;;
    prompt_lengths_varied) cmd=(python serving_tests/prompt_lengths.py --prompts varied "${FLAGS[@]}") ;;
  esac
  echo
  echo "######## $eval: ${cmd[*]}   ($(date '+%H:%M:%S'))"
  if PYTHONUNBUFFERED=1 "${cmd[@]}"; then
    done_ok+=("$eval")
  else
    echo "######## $eval FAILED (exit $?)"
    failed+=("$eval")
  fi
done

echo
echo "######## charts"
for folder in runs/natural-lengths runs/slo-capacity runs/output-lengths runs/starvation runs/prompt-lengths; do
  [[ -d "$folder" ]] && python serving_tests/plot_curves.py "$folder" || true
done

echo
echo "######## suite $CONFIG finished $(date '+%H:%M:%S')"
echo "ok:     ${done_ok[*]:-none}"
echo "failed: ${failed[*]:-none}"
echo "log:    $LOG"
((${#failed[@]} == 0))
