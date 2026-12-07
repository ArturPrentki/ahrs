#!/usr/bin/env bash
# Run on the LAB PC (x86_64, with internet and Docker), from the repository root.
# Builds the aarch64 IMU image under QEMU emulation, saves it to a file and, if you give the Jetson's
# address, copies image + compose file + driver config to ~/imu on the Jetson (needs ssh access).
#
#   bash scripts/build_imu_image_for_jetson.sh                 # only build and save
#   bash scripts/build_imu_image_for_jetson.sh user@192.168.123.xx   # ... and copy to the Jetson
#
# The emulated build is slow (expect 20-60 minutes the first time).
set -euo pipefail
JETSON="${1:-}"
ARCHIVE="state-estimator-imu_arm64.tar.gz"

[ -f Dockerfile.jetson.imu ] || { echo "run from the repository root (Dockerfile.jetson.imu not found)"; exit 1; }
[ -d src/microstrain_inertial ] || { echo "src/microstrain_inertial not found"; exit 1; }

echo ">> enabling arm64 emulation (needs internet, once per boot)"
docker run --privileged --rm tonistiigi/binfmt --install arm64 >/dev/null

echo ">> building the arm64 image"
docker buildx build --platform linux/arm64 -f Dockerfile.jetson.imu \
  -t state-estimator-imu:latest --load src/microstrain_inertial

echo ">> saving to $ARCHIVE"
docker save state-estimator-imu:latest | gzip > "$ARCHIVE"
ls -lh "$ARCHIVE"

if [ -n "$JETSON" ]; then
  echo ">> copying to $JETSON:~/imu"
  ssh "$JETSON" 'mkdir -p ~/imu'
  scp "$ARCHIVE" docker-compose.imu-run.yml src/go2_description/config/microstrain.yml "$JETSON":~/imu/
  echo
  echo "On the Jetson:"
  echo "  cd ~/imu && docker load < $ARCHIVE && echo ROS_DOMAIN_ID=37 > .env"
  echo "  docker compose -f docker-compose.imu-run.yml up -d && docker logs -f state-estimator-imu"
else
  echo "Copy $ARCHIVE, docker-compose.imu-run.yml and src/go2_description/config/microstrain.yml to ~/imu on the Jetson."
fi
