#!/usr/bin/env bash
# The CLRS-30 study: every (algorithm, model) pair as single-threaded jobs, longest first,
# executed by $WORKERS queue workers (default 4). Dijkstra's CLRS-30 data are byte-identical
# to Bellman-Ford's, so Tessera (never told a step count) is trained once and scored on both.
cd "$(dirname "$0")/.."
STEPS=${STEPS:-3000}
Q=results/clrs_queue.txt
job() { echo "python3 -m experiments.exp_clrs --alg $1 --model $2 --steps $STEPS --threads 1 > results/clrs_$1_$2_stdout.txt 2>&1"; }
{
  for a in strongly_connected_components articulation_points bridges dfs topological_sort; do job $a mpnn; done
  for a in strongly_connected_components articulation_points bridges dfs topological_sort \
           dag_shortest_paths mst_prim mst_kruskal bellman_ford bfs; do job $a tessera; done
  for a in dag_shortest_paths mst_kruskal mst_prim dijkstra bellman_ford bfs; do job $a mpnn; done
} > $Q
for _ in $(seq ${WORKERS:-4}); do scripts/worker.sh $Q & done
wait
python3 -m experiments.exp_clrs --alg dijkstra --model tessera --ckpt_alg bellman_ford \
  > results/clrs_dijkstra_tessera_stdout.txt 2>&1
