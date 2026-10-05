#!/usr/bin/env bash
# After a container restart: put every job that was started but never finished back at the
# front of queue $1 (the training scripts resume from their last saved state), and mark the
# interrupted starts as such in the log.
Q="$1"
cd "$(dirname "$0")/.."
started=$(grep ' start: ' "$Q.done" | sed 's/^[0-9:]* start: //' | sort -u)
ended=$(grep ' end (' "$Q.done" | sed 's/^[0-9:]* end ([0-9]*): //' | sort -u)
unfinished=$(comm -23 <(echo "$started") <(echo "$ended"))
if [ -n "$unfinished" ]; then
  { echo "$unfinished"; cat "$Q"; } > "$Q.new" && mv "$Q.new" "$Q"
  echo "$unfinished" | sed "s/^/$(date +%H:%M:%S) requeued: /" >> "$Q.done"
fi
echo "$(echo -n "$unfinished" | grep -c .) job(s) requeued; $(wc -l < "$Q") in queue"
