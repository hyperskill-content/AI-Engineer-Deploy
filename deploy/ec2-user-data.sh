#!/bin/bash
# EC2 user data for Amazon Linux 2023: runs once as root on first boot.
# Paste into "Advanced details > User data" when launching the instance,
# or pass with `aws ec2 run-instances --user-data file://deploy/ec2-user-data.sh`.
set -euxo pipefail

# Docker Engine
dnf install -y docker
systemctl enable --now docker
usermod -aG docker ec2-user

# 2 GB swap: t2/t3.micro have 1 GB RAM, and the app (LangChain + NeMo
# Guardrails, 2 Gunicorn workers) can exceed that while starting up.
if [ ! -f /swapfile ]; then
  dd if=/dev/zero of=/swapfile bs=1M count=2048
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  echo '/swapfile swap swap defaults 0 0' >> /etc/fstab
fi
