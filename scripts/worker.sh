#!/usr/bin/env bash
# Minimal job queue: each worker pops the first line of $1 (under a lock) and runs it, until
# the file is empty. Start as many workers as there are free cores; add more at any time.
Q="$1"
cd "$(dirname "$0")/.."
while true; do
  job=$(flock "$Q.lock" bash -c "head -n 1 '$Q'; sed -i 1d '$Q'")
  [ -z "$job" ] && break
  echo "$(date +%H:%M:%S) start: $job" >> "$Q.done"
  bash -c "$job"
  echo "$(date +%H:%M:%S) end ($?): $job" >> "$Q.done"
done
