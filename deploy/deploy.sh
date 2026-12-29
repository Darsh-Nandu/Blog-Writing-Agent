#!/usr/bin/env bash
# Put the public site on a server that has Docker. See deploy/README.md.
#
#   SERVER=user@host ./deploy/deploy.sh
#
# Builds the image here, sends it over, starts it, and goes back to the version
# before it when the new one does not answer.
set -euo pipefail
cd "$(dirname "$0")/.."

: "${SERVER:?Set SERVER, such as SERVER=ubuntu@example.com}"
: "${SITE:?Set SITE to the name people will visit, such as SITE=blog.example.com}"
SSH="ssh ${SSH_OPTIONS:-}"
LINK="${LINK:-}" # A container on the server to reach as http://gateway, if the models run there.
PORT="${PORT:-8200}"
IMAGE="blog-agent:$(date -u +%Y%m%d-%H%M%S)"

docker build --quiet --platform linux/amd64 --tag "$IMAGE" . >/dev/null
echo "Sending $IMAGE"
docker save "$IMAGE" | gzip | $SSH "$SERVER" 'gunzip | sudo docker load'

$SSH "$SERVER" "sudo IMAGE='$IMAGE' SITE='$SITE' LINK='$LINK' PORT='$PORT' bash -s" <<'REMOTE'
set -euo pipefail
ENV_FILE=/opt/blog-agent/env
[ -f "$ENV_FILE" ] || { echo "$ENV_FILE is missing. See deploy/README.md."; exit 1; }

old=""
if docker container inspect blog-agent >/dev/null 2>&1; then
  old=blog-agent-before
  docker rm --force "$old" >/dev/null 2>&1 || true
  docker stop --time 10 blog-agent >/dev/null
  docker rename blog-agent "$old"
fi

# It gives way to everything else on the server: little memory, low priority, no privileges.
started=yes
docker run --detach --name blog-agent --restart unless-stopped \
  --env-file "$ENV_FILE" --env BLOG_AGENT_PUBLIC=true --env FORWARDED_ALLOW_IPS='*' \
  --publish "127.0.0.1:$PORT:8000" --volume blog-agent-data:/data ${LINK:+--link "$LINK:gateway"} \
  --memory 320m --memory-swap 640m --cpu-shares 256 --pids-limit 200 --oom-score-adj 800 \
  --read-only --tmpfs /tmp:size=16m --cap-drop ALL --security-opt no-new-privileges \
  --log-opt max-size=5m --log-opt max-file=2 \
  "$IMAGE" blog-agent serve --host 0.0.0.0 --no-open --allow-host "$SITE" >/dev/null || started=no

for _ in $(seq 40); do
  [ "$started" = yes ] || break
  if curl --fail --silent --max-time 3 "http://127.0.0.1:$PORT/api/health"; then
    echo
    [ -z "$old" ] || docker rm "$old" >/dev/null
    # Only the images of this app, and never the one that is running.
    docker images blog-agent --format '{{.Repository}}:{{.Tag}}' | grep -v "^$IMAGE$" |
      xargs --no-run-if-empty docker rmi >/dev/null 2>&1 || true
    echo "$IMAGE is running on 127.0.0.1:$PORT"
    exit 0
  fi
  sleep 1
done

echo "The new version does not answer. Its last words:"
docker logs --tail 20 blog-agent 2>&1 || true
docker rm --force blog-agent >/dev/null 2>&1 || true
if [ -n "$old" ]; then
  docker rename "$old" blog-agent
  docker start blog-agent >/dev/null
  echo "The version before it is running again."
fi
exit 1
REMOTE
