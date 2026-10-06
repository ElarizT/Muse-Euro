#!/usr/bin/env bash
# Round 3 (reasoning inside text): five models side by side, one CPU thread each. Every run
# resumes from checkpoints/resume_lm3_<model>.pt, so rerunning this script after an
# interruption continues where each run stopped; finished runs are skipped.
cd "$(dirname "$0")/.."
for m in gpt gpt8 rules4 hybrid hybrid2 gpt-cot; do
  if [ ! -f "results/lm3_${m}.json" ] && ! pgrep -f "exp_lm3 --model ${m} " > /dev/null; then
    nohup python3 -m experiments.exp_lm3 --model "$m" --threads 1 >> "results/lm3_${m}.stdout" 2>&1 &
  fi
done
