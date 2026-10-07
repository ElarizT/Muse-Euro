#!/usr/bin/env bash
# Round 3 (reasoning inside text): models train side by side, one CPU thread each, at most
# MAX_PROCS at a time (later models wait for a free slot). Interrupted work continues where it
# stopped: training resumes from checkpoints/resume_lm3_<model>.pt, and a model whose final
# weights exist but whose results do not gets its (resumable) evaluation rerun, never retrained.
cd "$(dirname "$0")/.."
MAX=${MAX_PROCS:-5}
for m in gpt gpt8 rules4 hybrid2 gpt-cot gpt-aux hybrid2-aux; do
  if [ ! -f "results/lm3_${m}.json" ] && [ ! -f "results/lm3_${m}.skip" ] && ! pgrep -f "exp_lm3 --model ${m} " > /dev/null; then
    if [ "$(pgrep -fc 'experiments.exp_lm3 --model')" -lt "$MAX" ]; then
      extra=""
      if [ -f "checkpoints/lm3_${m}.pt" ] && [ ! -f "checkpoints/resume_lm3_${m}.pt" ]; then extra="--eval_only"; fi
      nohup python3 -m experiments.exp_lm3 --model "$m" --threads 1 $extra >> "results/lm3_${m}.stdout" 2>&1 &
      sleep 1
    fi
  fi
done
