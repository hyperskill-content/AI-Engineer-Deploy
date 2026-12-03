#!/usr/bin/env bash
# Run on the EC2 instance: pull the image and (re)start the container on port 80.
#
# Usage: ./run-on-ec2.sh <image> [env-file]
#   e.g. ./run-on-ec2.sh public.ecr.aws/a1b2c3d4/hypersite:latest ~/.env
#
# The env file must not quote values: Docker's --env-file keeps quotes literally.
set -euo pipefail

IMAGE="${1:?image required, e.g. public.ecr.aws/<alias>/hypersite:latest}"
ENV_FILE="${2:-$HOME/.env}"

[ -f "$ENV_FILE" ] || { echo "Missing $ENV_FILE"; exit 1; }
chmod 600 "$ENV_FILE"

docker pull "$IMAGE"
docker rm -f hypersite 2>/dev/null || true
docker run -d \
  -p 80:8000 \
  --name hypersite \
  --restart always \
  --env-file "$ENV_FILE" \
  "$IMAGE"

echo "Started. Follow startup with: docker logs -f hypersite"
