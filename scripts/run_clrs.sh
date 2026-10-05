#!/usr/bin/env bash
# The CLRS-30 study: every (algorithm, model) pair as a single-threaded job, executed by
# $WORKERS queue workers (default 4; more can join later with scripts/worker.sh $Q).
# Dijkstra's CLRS-30 data are byte-identical to Bellman-Ford's (only the hint-trajectory
# length differs), so the Tessera models, which are never told a step count, are trained
# once on bellman_ford and scored on both; the MPNN uses Dijkstra's own (longer) step counts.
cd "$(dirname "$0")/.."
STEPS=${STEPS:-3000}
Q=results/clrs_queue.txt
LONG="strongly_connected_components articulation_points bridges dfs topological_sort"
SHORT="dag_shortest_paths mst_kruskal mst_prim bellman_ford bfs"
job() { echo "python3 -m experiments.exp_clrs --alg $1 --model $2 --steps $STEPS --threads 1 > results/clrs_$1_$2_stdout.txt 2>&1"; }
{
  for a in $LONG; do job $a mpnn; done
  for a in $LONG $SHORT; do job $a tessera; done
  for a in $SHORT dijkstra; do job $a mpnn; done
  for a in $LONG $SHORT; do job $a tessera-free; done
} > $Q
for _ in $(seq ${WORKERS:-4}); do scripts/worker.sh $Q & done
wait
for m in tessera tessera-free; do      # after every worker is done (the bellman_ford checkpoints exist)
  python3 -m experiments.exp_clrs --alg dijkstra --model $m --ckpt_alg bellman_ford \
    > results/clrs_dijkstra_${m}_stdout.txt 2>&1
done
