#!/usr/bin/env bash
#
# Set up a fresh Ubuntu EC2 instance to run the smartphone assistant API.
#
# What it does, in order:
#   1. Adds a swap file, so a 1 GB free-tier instance does not run out of
#      memory (the two Gunicorn workers use about 650 MB under load).
#   2. Installs Docker Engine from Docker's official apt repository.
#   3. Lets the login user run docker without sudo (takes effect at next login).
#   4. Pulls the image and starts the container on port 80, if ./.env exists.
#
# Usage (on the instance, from the directory holding .env):
#   bash setup_ec2.sh
#
# The script is safe to run again: each step checks whether it is already
# done. Rerunning it also pulls the latest image and recreates the container.

set -euo pipefail

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
IMAGE="ghcr.io/bradenlimb/ai-engineer-deploy:latest"
CONTAINER_NAME="hypersite"
HOST_PORT=80          # Port the app is reachable on from the internet
CONTAINER_PORT=8000   # Port Gunicorn listens on inside the container
SWAP_SIZE="2G"        # Swap file size (2 GiB)
SWAP_FILE="/swapfile"
ENV_FILE="$(pwd)/.env"

# ---------------------------------------------------------------------------
# 1. Swap file
# ---------------------------------------------------------------------------
# swapon --show prints nothing when no swap is active
if [ -z "$(swapon --show)" ]; then
    echo "==> Adding ${SWAP_SIZE} swap file at ${SWAP_FILE}"
    sudo fallocate -l "${SWAP_SIZE}" "${SWAP_FILE}"
    sudo chmod 600 "${SWAP_FILE}"   # Only root may read it (it can hold memory contents)
    sudo mkswap "${SWAP_FILE}"
    sudo swapon "${SWAP_FILE}"
    # Keep the swap file after a reboot
    echo "${SWAP_FILE} none swap sw 0 0" | sudo tee -a /etc/fstab > /dev/null
else
    echo "==> Swap already enabled, skipping"
fi

# ---------------------------------------------------------------------------
# 2. Docker Engine (official instructions for Ubuntu)
# ---------------------------------------------------------------------------
if ! command -v docker > /dev/null; then
    echo "==> Installing Docker Engine"
    sudo apt-get update
    sudo apt-get install -y ca-certificates curl

    # Add Docker's signing key so apt can verify the packages
    sudo install -m 0755 -d /etc/apt/keyrings
    sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
    sudo chmod a+r /etc/apt/keyrings/docker.asc

    # Add Docker's apt repository for this Ubuntu release and CPU architecture
    # shellcheck disable=SC1091  # os-release exists on every Ubuntu system
    codename="$(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")"
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${codename} stable" \
        | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

    sudo apt-get update
    sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

    # Start Docker now and on every boot (so --restart always brings the app back)
    sudo systemctl enable --now docker
else
    echo "==> Docker already installed, skipping"
fi

# ---------------------------------------------------------------------------
# 3. Run docker without sudo
# ---------------------------------------------------------------------------
# The group change applies to new logins; this script keeps using sudo
if ! id -nG "${USER}" | grep -qw docker; then
    echo "==> Adding ${USER} to the docker group (log out and back in to use it)"
    sudo usermod -aG docker "${USER}"
fi

# ---------------------------------------------------------------------------
# 4. Pull the image and start the container
# ---------------------------------------------------------------------------
if [ ! -f "${ENV_FILE}" ]; then
    echo
    echo "No .env file found at ${ENV_FILE}."
    echo "Create it (unquoted KEY=value lines, see .env.sample), then rerun this script."
    exit 1
fi

# The .env file holds API keys, so only the owner may read it
chmod 600 "${ENV_FILE}"

echo "==> Pulling ${IMAGE}"
sudo docker pull "${IMAGE}"

# Replace any existing container so a rerun picks up the new image
if sudo docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
    echo "==> Removing the old ${CONTAINER_NAME} container"
    sudo docker rm -f "${CONTAINER_NAME}" > /dev/null
fi

echo "==> Starting ${CONTAINER_NAME} on port ${HOST_PORT}"
sudo docker run \
    -d \
    -p "${HOST_PORT}:${CONTAINER_PORT}" \
    --name "${CONTAINER_NAME}" \
    --restart always \
    --env-file "${ENV_FILE}" \
    "${IMAGE}"

echo
echo "Done. The app takes up to a minute to start. Check it with:"
echo "  curl http://localhost/health"
echo "  sudo docker logs -f ${CONTAINER_NAME}"
