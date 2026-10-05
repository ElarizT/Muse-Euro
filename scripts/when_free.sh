#!/usr/bin/env bash
# Run each argument (a shell command) in turn, each one only when fewer than $MAXJOBS
# experiment processes are running, so the machine is never oversubscribed.
cd "$(dirname "$0")/.."
MAXJOBS=${MAXJOBS:-4}
for cmd in "$@"; do
  until [ "$(pgrep -fc '^python3 -m experiments')" -lt "$MAXJOBS" ]; do sleep 20; done
  echo "$(date +%H:%M:%S) start: $cmd"
  bash -c "$cmd"
  echo "$(date +%H:%M:%S) end: $cmd"
done
