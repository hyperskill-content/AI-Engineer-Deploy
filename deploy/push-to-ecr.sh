#!/usr/bin/env bash
# Build the image for EC2 (x86_64) and push it to an Amazon ECR Public repository.
#
# Usage: deploy/push-to-ecr.sh <registry-alias> [repository] [tag]
#   e.g. deploy/push-to-ecr.sh a1b2c3d4 hypersite latest
#
# Requires: Docker, AWS CLI v2 configured with an IAM user (`aws configure`).
# ECR Public lives in us-east-1 regardless of where the EC2 instance runs.
set -euo pipefail

ALIAS="${1:?registry alias required (see ECR Public > Repositories)}"
REPO="${2:-hypersite}"
TAG="${3:-latest}"
IMAGE="public.ecr.aws/${ALIAS}/${REPO}:${TAG}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

aws ecr-public get-login-password --region us-east-1 \
  | docker login --username AWS --password-stdin public.ecr.aws

# t2/t3.micro are x86_64; build for that even on Apple Silicon.
docker build --platform linux/amd64 -t "$IMAGE" "$ROOT/starter_code"
docker push "$IMAGE"

echo "Pushed $IMAGE"
