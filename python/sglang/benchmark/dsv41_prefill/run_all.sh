#!/usr/bin/env bash
# One-click DeepSeek-V4.1-Flash Prefill benchmark on a single eight-card
# Ascend 950DT host with host CANN 9.3.0. Run it inside the prepared
# container after `bash repro.sh prepare` has succeeded once.
#
# Usage (from this directory):
#   bash run_all.sh                    # offline tier 4096
#   bash run_all.sh 2048 8192 16384    # offline, given per-rank tiers
#   bash run_all.sh serve              # native vs DeepGEMM HTTP comparison
#
# Environment:
#   MODEL_PATH      model directory (auto-resolved when unset)
#   P8_CPU_LAYOUT   per-rank 12-CPU ranges (four 950DT hosts share the default)
#   SHORT=1         quick smoke validation (serve mode: 1k prefix, 1 step)

set -euo pipefail

kit=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
work=${WORK_DIR:-"$kit/.work-cann930"}
logdir="$kit/logs"
mkdir -p "$logdir" "$kit/results"

fail() { printf 'run_all: %s\n' "$*" >&2; exit 2; }

# --- Model path: explicit env, known names, then a single auto-match. ---
resolve_model_path() {
    local d
    for d in \
        /mnt/share/weight/DeepSeek-V4.1-Flash-1017 \
        /mnt/share/weight/DeepSeek-V4.1-Flash; do
        [[ -r "$d/config.json" ]] && { printf '%s\n' "$d"; return 0; }
    done
    local candidates
    mapfile -t candidates < <(
        ls -d /mnt/share/weight*/DeepSeek-V4.1-Flash* 2>/dev/null |
            while read -r d; do [[ -r "$d/config.json" ]] && echo "$d"; done
    )
    if (( ${#candidates[@]} == 1 )); then
        printf '%s\n' "${candidates[0]}"
        return 0
    fi
    echo "run_all: cannot resolve the model directory." >&2
    (( ${#candidates[@]} )) && printf 'candidates:\n  %s\n' "${candidates[@]}" >&2
    echo "set MODEL_PATH explicitly." >&2
    return 1
}

MODEL_PATH=${MODEL_PATH:-$(resolve_model_path)}
export MODEL_PATH
: "${P8_CPU_LAYOUT:=288-299;300-311;312-323;324-335;96-107;108-119;120-131;132-143}"
export P8_CPU_LAYOUT

# --- Preconditions: prepare must have succeeded once. ---
[[ -d "$work/sglang" ]] || fail "no $work/sglang worktree; run: bash repro.sh prepare"
compgen -G "$work/deepgemm/build/lib.*/deep_gemm/_C*.so" >/dev/null \
    || fail "DeepGEMM extension missing; run: bash repro.sh prepare"
[[ -d "$work/adapter" ]] || fail "no $work/adapter; run: bash repro.sh prepare"
[[ -r "$MODEL_PATH/config.json" ]] || fail "no config.json under $MODEL_PATH"

echo "== run_all =="
echo "model : $MODEL_PATH"
echo "layout: $P8_CPU_LAYOUT"
npu-smi info 2>/dev/null | python3 "$kit/check_idle.py" || fail "NPU cards are not idle"

print_offline_result() {
    python3 - "$1" "$2/result.json" <<'PY'
import json, sys
tier, path = sys.argv[1], sys.argv[2]
r = json.load(open(path))
case = r.get("ch" + tier) or next(iter(r.values()))
print("  %-6s finished=%s new_tokens=%s steps=%s mean_step_ms=%.1f "
      "tps_per_card=%.0f first_token_p50_ms=%.0f"
      % (tier, case.get("finished"), case.get("new_tokens"),
         case.get("measured_steps"), case.get("mean_common_step_ms", 0.0),
         case.get("input_tps_per_card", 0.0), case.get("first_token_p50_ms", 0.0)))
PY
}

run_offline() {
    local tier run_id out
    for tier in "$@"; do
        run_id=$(date +%Y%m%d-%H%M%S)
        out="$kit/results/$run_id-$tier"
        echo "== offline tier $tier -> $out =="
        bash "$kit/repro.sh" offline-check "$tier" --out "$out" \
            | tee "$logdir/$run_id-$tier-plan.json"
        bash "$kit/repro.sh" offline "$tier" --out "$out" \
            2>&1 | tee "$logdir/$run_id-$tier.log"
        [[ -f "$out/result.json" ]] || fail "tier $tier produced no result.json"
        print_offline_result "$tier" "$out"
    done
}

wait_ready() {
    python3 - "$1" <<'PY'
import os, sys
import json, time, urllib.request
pid = int(sys.argv[1])
url = "http://127.0.0.1:30197/server_info"
deadline = time.time() + 2400
while time.time() < deadline:
    try:
        os.kill(pid, 0)
    except OSError:
        raise SystemExit("server process exited before becoming ready")
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            json.load(r)
        print("server ready")
        raise SystemExit(0)
    except SystemExit:
        raise
    except Exception:
        time.sleep(10)
raise SystemExit("server not ready within 40 minutes")
PY
}

stop_server() {
    local pid=$1
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
        kill -0 "$pid" 2>/dev/null || return 0
        sleep 2
    done
    kill -KILL "$pid" 2>/dev/null || true
}

run_serve_arm() {
    local mode=$1 out=$2 run_id pid provider
    run_id=$(date +%Y%m%d-%H%M%S)
    echo "== serve $mode -> $logdir/serve-$mode-$run_id.log =="
    bash "$kit/repro.sh" serve "$mode" >"$logdir/serve-$mode-$run_id.log" 2>&1 &
    pid=$!
    if ! wait_ready "$pid"; then
        stop_server "$pid"
        fail "serve $mode did not become ready; see $logdir/serve-$mode-$run_id.log"
    fi
    provider=cann
    [[ $mode == deepgemm ]] && provider=deepgemm
    local bench_args=(--provider "$provider" --out "$out")
    if (( ${SHORT:-0} )); then
        bench_args+=(--prefix-tokens 1024 --new-tokens 1024 --warmup 1 --steps 1)
    fi
    python3 "$kit/bench_prefill.py" "${bench_args[@]}"
    stop_server "$pid"
    [[ -s "$out" ]] || fail "serve $mode produced no $out"
}

run_serve() {
    rm -f native.json deepgemm.json
    run_serve_arm native native.json
    run_serve_arm deepgemm deepgemm.json
    python3 "$kit/compare.py" native.json deepgemm.json
    if (( ${SHORT:-0} )); then
        echo "(SHORT=1: smoke-test numbers only, not comparable)"
    fi
}

case "${1:-4096}" in
    serve) shift $(($# ? 1 : 0)); run_serve "$@" ;;
    *) run_offline "${@:-4096}" ;;
esac
