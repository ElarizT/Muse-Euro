#!/usr/bin/env bash
# Watch the round-3 runs: print each new evaluation line, keep the launcher going (it resumes
# runs that died and starts queued ones), report a run that stopped without results, and exit
# when all have written their results. A run that dies 3 times is marked to be skipped.
cd "$(dirname "$0")/.."
MODELS="gpt gpt8 rules4 hybrid2 gpt-cot gpt-aux hybrid2-aux"
declare -A n was crashes
STATE=results/.watch_lm3_state      # lines already reported per log, so a re-armed watch resumes
for m in $MODELS; do
  n[$m]=$(awk -v m="$m" '$1 == m {print $2}' "$STATE" 2>/dev/null); n[$m]=${n[$m]:-0}
  was[$m]=0; crashes[$m]=0
done
while true; do
  for m in $MODELS; do
    f=results/lm3_$m.log
    c=$(wc -l < "$f" 2>/dev/null || echo 0)
    if [ "$c" -gt "${n[$m]}" ]; then
      tail -n +$((n[$m] + 1)) "$f" | grep -E "^it |resumed|text test|^default:|^T8:|^T32:|^eps" | sed "s/^/[$m] /" | cut -c1-220
      n[$m]=$c
      for k in $MODELS; do echo "$k ${n[$k]}"; done > "$STATE"
    fi
    if pgrep -f "exp_lm3 --model $m " > /dev/null; then
      was[$m]=1
    elif [ "${was[$m]}" = 1 ] && [ ! -f results/lm3_$m.json ]; then
      was[$m]=0; crashes[$m]=$((crashes[$m] + 1))
      echo "[$m] STOPPED without results (${crashes[$m]}/3); last output: $(tail -n 2 results/lm3_$m.stdout 2>/dev/null | tr '\n' ' ' | cut -c1-200)"
      [ "${crashes[$m]}" -ge 3 ] && touch results/lm3_$m.skip && echo "[$m] marked to be skipped"
    fi
  done
  scripts/run_lm3.sh
  done_all=1
  for m in $MODELS; do [ -f results/lm3_$m.json ] || [ -f results/lm3_$m.skip ] || done_all=0; done
  if [ "$done_all" = 1 ]; then echo "all runs finished"; exit 0; fi
  sleep 60
done
