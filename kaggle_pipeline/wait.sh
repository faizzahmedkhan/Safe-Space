#!/bin/sh
# Block until every given kernel slug finishes; print each final status.
K="$HOME/.local/kaggle-env/bin/kaggle"
pending="$*"
fails=0
while [ -n "$pending" ]; do
  next=""
  for s in $pending; do
    st=$($K kernels status "faizzahmedkhan/$s" 2>&1)
    case "$st" in
      *COMPLETE*|*ERROR*|*CANCEL*) echo "$(date '+%H:%M') $s $st" ;;
      *) next="$next $s" ;;
    esac
  done
  pending=$next
  [ -n "$pending" ] && sleep 90
done
exit 0
