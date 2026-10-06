#!/usr/bin/env bash
# Watch the round-3 runs: print each new evaluation line, relaunch a run that died (at most
# 3 times per watch), and exit when all five have written their results.
cd "$(dirname "$0")/.."
MODELS="gpt gpt8 rules4 hybrid gpt-cot"
declare -A n relaunch
for m in $MODELS; do n[$m]=$(wc -l < results/lm3_$m.log 2>/dev/null || echo 0); relaunch[$m]=0; done
while true; do
  for m in $MODELS; do
    f=results/lm3_$m.log
    c=$(wc -l < "$f" 2>/dev/null || echo 0)
    if [ "$c" -gt "${n[$m]}" ]; then
      tail -n +$((n[$m] + 1)) "$f" | grep -E "^it |resumed|text test|^default:|^T8:|^T32:|^eps" | sed "s/^/[$m] /" | cut -c1-220
      n[$m]=$c
    fi
    if [ ! -f results/lm3_$m.json ] && ! pgrep -f "exp_lm3 --model $m " > /dev/null; then
      if [ "${relaunch[$m]}" -lt 3 ]; then
        relaunch[$m]=$((relaunch[$m] + 1))
        echo "[$m] NOT RUNNING (relaunch ${relaunch[$m]}/3); last output: $(tail -n 2 results/lm3_$m.stdout 2>/dev/null | tr '\n' ' ' | cut -c1-200)"
        scripts/run_lm3.sh
      elif [ "${relaunch[$m]}" -eq 3 ]; then
        relaunch[$m]=4; echo "[$m] STILL DYING after 3 relaunches: giving up on it"
      fi
    fi
  done
  if [ -f results/lm3_gpt.json ] && [ -f results/lm3_gpt8.json ] && [ -f results/lm3_rules4.json ] && \
     [ -f results/lm3_hybrid.json ] && [ -f results/lm3_gpt-cot.json ]; then
    echo "all five runs finished"; exit 0
  fi
  sleep 60
done
