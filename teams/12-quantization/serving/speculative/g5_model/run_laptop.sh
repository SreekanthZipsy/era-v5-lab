#!/usr/bin/env bash
# The numbers in speculative/g5_model/README.md and kv_cache/g5_model/README.md, in order.
#   ./run_laptop.sh [stage ...]   stages: data train init costs accept gguf memory report
#   WEIGHTS=random ./run_laptop.sh init costs gguf memory report   # no training (what the READMEs report)
#   ./run_laptop.sh data train costs accept gguf memory report      # trained toy target, draft and heads (~3.5 h)
# On a 36 GB M3 Pro. Nothing else should use the GPU meanwhile.
set -euo pipefail
shopt -s nullglob
cd "$(dirname "$0")"
PY=${PY:-~/.venvs/era-spec/bin/python}
CONVERT_PY=${CONVERT_PY:-$(cd ../../../../.. && pwd)/work/.venv-convert/bin/python}   # transformers 4.x, for export_hf.py
LLAMA=${LLAMA:-~/.cache/era-g12-spec/llama.cpp-bias}                    # b11669 + llama_cpp_bias/granite-bias.patch
R=${RUNS:-~/.cache/era-g12-spec/runs}
G=~/.cache/era-g12-spec/gguf
S=$([ "${WEIGHTS:-trained}" = random ] && echo _random || echo "")
LC=../../kv_cache/g5_model
DRAFT=(--layers 2 --width 256 --heads 4 --kv-heads 2 --experts 4 --ffn 512)
mkdir -p "$R" results "$LC/results"

data() { $PY train.py data --train-tokens 8000000 --val-tokens 300000; }

train() {
  $PY train.py lm --out "$R/target.pt" --steps 1400 --batch 8 --seq 256 --log-every 50 > "$R/target.log" 2>&1
  $PY train.py lm --out "$R/draft.pt" "${DRAFT[@]}" --steps 1200 --batch 8 --seq 256 \
    --distill-from "$R/target.pt" --log-every 50 > "$R/draft.log" 2>&1
  $PY train.py heads --target "$R/target.pt" --kinds A,Bh,B --out-dir "$R" --steps 600 --batch 8 --seq 256 \
    --log-every 50 > "$R/heads.log" 2>&1
}

init() {
  $PY train.py init --out "$R/target_random.pt"
  $PY train.py init --out "$R/draft_random.pt" "${DRAFT[@]}"
}

costs() {
  $PY bench.py costs --device mps --contexts 256 2048 8192 --out results/costs_mps.json
  $PY bench.py costs --device cpu --contexts 256 2048 --reps 7 --out results/costs_cpu.json
}

accept() {
  $PY bench.py accept --device mps --target "$R/target.pt" --draft "$R/draft.pt" --heads "$R" --out results/accept_mps.json
}

gguf() {
  for m in target draft; do
    $PY gguf_spec.py export --checkpoint "$R/$m$S.pt" --name "$m$S" --work "$G" --llama-src "$LLAMA" \
      --convert-python "$CONVERT_PY"
  done
  run="$PY gguf_spec.py run --bin $LLAMA/build/bin --synth-alphas 0.6 0.8 0.9"
  for q in f16 q8_0; do
    $run --target "$G/target$S-$q.gguf" --draft "$G/draft$S-$q.gguf" --out "results/gguf_metal_$q$S.json"
  done
  $run --target "$G/target$S-q8_0.gguf" --draft "$G/draft$S-q8_0.gguf" --ngl 0 --ks 1 3 --synth-alphas 0.8 \
    --rounds 1 --out "results/gguf_cpu_q8_0$S.json"
  $PY gguf_spec.py run --bin "$LLAMA/build/bin" --target "$G/target$S-f16.gguf" --draft "$G/target$S-f16.gguf" \
    --ks 3 --prompts 10 --rounds 1 --out "results/gguf_metal_f16_self$S.json"
}

memory() {
  $PY $LC/long_context.py formula
  $PY $LC/long_context.py sweep --device mps --out $LC/results/memory_mps.json
  $PY $LC/long_context.py sweep --device mps --models dryrun2 --cache-dtypes float32 --contexts 8192 32768 \
    --out $LC/results/memory_mps.json
  $PY $LC/long_context.py sweep --device mps --models dryrun2 --attn sdpa --out $LC/results/memory_mps.json
  $PY $LC/long_context.py sweep --device cpu --models dryrun2 --out $LC/results/memory_cpu.json
  for t in 2048 4096 8192; do
    $PY $LC/long_context.py reference --device mps --context $t --out $LC/results/reference_mps.json
    $PY $LC/long_context.py reference --device cpu --context $t --out $LC/results/reference_cpu.json
  done
}

report() {
  $PY bench.py report results/costs_*.json results/accept_*.json
  $PY gguf_spec.py report results/gguf_*.json
  $PY $LC/long_context.py report
}

stages=("$@")
[ ${#stages[@]} -eq 0 ] && stages=(data train costs accept gguf memory report)
for s in "${stages[@]}"; do echo "== $s $(date +%T)"; "$s"; done
