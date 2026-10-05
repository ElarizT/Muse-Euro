#!/usr/bin/env bash
# After every CLRS job is done: score the Bellman-Ford-trained Tessera models on Dijkstra's
# (byte-identical) data, then rebuild the benchmark tables and figures.
cd "$(dirname "$0")/.."
for m in tessera tessera-free; do
  python3 -m experiments.exp_clrs --alg dijkstra --model $m --ckpt_alg bellman_ford --threads ${THREADS:-1} \
    > results/clrs_dijkstra_${m}_stdout.txt 2>&1
done
python3 -m experiments.make_benchmarks
