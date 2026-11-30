#!/usr/bin/env bash
# Option B for Kaggle: expose relay.py (127.0.0.1:8899) through a temporary cloudflared quick tunnel.
# Usage: tunnel.sh <token>   -> prints the relay URL to give build_notebook.py --relay
# Stop it afterwards:  kill $(cat /tmp/cf_relay.pid)
#
# --config points at an EMPTY file on purpose: if you also run a named tunnel, ~/.cloudflared/config.yml has an
# ingress list ending in http_status:404, and a quick tunnel would load it and answer 404 to everything.
# Start this from a script (as here), and never stop it with `pkill -f`/`pgrep -f` inside an ssh command line:
# the pattern matches the ssh command itself and kills your session.
set -u
TOK=$1
echo "{}" > /tmp/cf_empty.yml
setsid nohup cloudflared tunnel --config /tmp/cf_empty.yml --no-autoupdate --url http://127.0.0.1:8899 \
  > /tmp/cf_relay.log 2>&1 < /dev/null &
echo $! > /tmp/cf_relay.pid
for i in $(seq 45); do grep -q "Registered tunnel connection" /tmp/cf_relay.log && break; sleep 2; done
U=$(grep -oE "https://[a-z0-9-]+\.trycloudflare\.com" /tmp/cf_relay.log | head -1)
for i in 1 2 3 4 5 6; do
  c=$(curl -s -o /dev/null -w "%{http_code}" "$U/$TOK/bundle.tar.gz"); echo "check $i: HTTP $c"
  [ "$c" = 200 ] && break; sleep 8
done
echo "RELAY URL: $U/$TOK"
