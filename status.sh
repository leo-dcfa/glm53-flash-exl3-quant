#!/bin/bash
# One line per machine: the running exl3 container, memory in use, and the latest progress line of its newest log.
# Machines: NODES in local.env ("local" plus hosts reachable by ssh without a password); default "local".
. "$(dirname "$0")/config.sh"
for h in ${NODES:-local}; do
  if [ $h = local ]; then c="bash -c"; else c="ssh -n -o BatchMode=yes $h"; fi
  $c 'n=$(docker ps --format "{{.Names}}" | grep exl3 | head -1); m=$(free -g | awk "/Mem/{print \$3}")
      l=$(ls -t '"$Q"'/logs/*.log 2>/dev/null | head -1)
      echo "$(hostname) | ${n:-idle} | ${m}G | $(tail -c 3000 "$l" 2>/dev/null | tr "\r" "\n" | grep -E "Quantized|Captur|Loading|== |DONE|rror" | tail -1 | cut -c1-150)"'
done
