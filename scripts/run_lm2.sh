#!/usr/bin/env bash
# enwik8 byte-level LM (experiments/exp_lm2.py). Needs data_ext/enwik8/enwik8.zip
# (http://mattmahoney.net/dc/enwik8.zip). Every model trains with one CPU thread; runs that
# are compared are launched side by side so they share machine conditions. All runs resume
# from checkpoints/resume_lm2_*.pt if interrupted (rerun the same command).
cd "$(dirname "$0")/.."
# Round 2a: four designs, 30 minutes each
for m in gpt tessera1 tessera2 tessera2-final; do
  python3 -m experiments.exp_lm2 --model $m --minutes 30 --threads 1 > results/lm2_${m}.stdout 2>&1 &
done
wait
# Round 2b: compute-matched runs. The transformer gets a 180-minute budget (4,370 steps);
# the v3 rules get the same budget; the v4 rule and the two controls get exactly 4,370 steps.
for m in gpt tessera3 tessera3-rand; do
  python3 -m experiments.exp_lm2 --model $m --minutes 180 --threads 1 --tag _long > results/lm2_${m}_long.stdout 2>&1 &
done
wait
for m in tessera4 gpt3 rules4 rules3; do
  python3 -m experiments.exp_lm2 --model $m --steps 4370 --threads 1 --tag _long > results/lm2_${m}_long.stdout 2>&1 &
done
wait
# The Library (hashed n-gram memory, docs/TESSERA.md 4.5), given to both model families
for m in gpt-lib tessera3-rand-lib; do
  python3 -m experiments.exp_lm2 --model $m --steps 4370 --threads 1 --tag _long > results/lm2_${m}_long.stdout 2>&1 &
done
wait
# A second seed for the transformer and the 4- and 3-block rule stacks
for m in gpt rules4 rules3; do
  python3 -m experiments.exp_lm2 --model $m --steps 4370 --threads 1 --seed 1 --tag _long_s1 > results/lm2_${m}_long_s1.stdout 2>&1 &
done
wait
for m in gpt gpt3 rules4 rules3 tessera3 tessera3-rand tessera4 gpt-lib tessera3-rand-lib; do
  python3 -m experiments.exp_lm2 --model $m --tag _long --extra_eval --threads 1
done
