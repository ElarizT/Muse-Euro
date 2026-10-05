#!/usr/bin/env bash
# Penn Treebank character-level LM: the four models train SIDE BY SIDE, one CPU thread each,
# for the same number of minutes, so they share identical machine conditions.
cd "$(dirname "$0")/.."
MIN=${MINUTES:-60}
for m in gpt tessera-c tessera-d tessera-loc; do
  python3 -m experiments.exp_lm --model $m --threads 1 --minutes $MIN > results/lm_${m}_stdout.txt 2>&1 &
done
wait
