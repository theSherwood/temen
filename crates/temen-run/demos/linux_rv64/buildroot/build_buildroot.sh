#!/usr/bin/env bash
# Reproducibly build the RV64GC Linux 6.6 + Xorg/Openbox + mtPaint + Claws Mail image (#3549).
# Produces:
#   $OUT/Image            unmodified RV64GC Linux 6.6 kernel
#   $OUT/rootfs.squashfs  read-only SquashFS rootfs mounted on /dev/vda via virtio-blk
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BR_VER="${BUILDROOT_VERSION:-2024.11.1}"
OUT="${TEMEN_LINUX_IMG_OUT:-/tmp/temen_linux_rv64_img}"
WORK="${TEMEN_BUILDROOT_WORK:-/tmp/temen_buildroot_work}"
mkdir -p "$OUT" "$WORK"

if [ ! -d "$WORK/buildroot-$BR_VER" ]; then
  echo "Fetching buildroot-$BR_VER ..."
  curl -fsSL "https://buildroot.org/downloads/buildroot-$BR_VER.tar.xz" | tar -xJ -C "$WORK"
fi

cat > "$HERE/external.desc" <<'EOF'
name: TEMEN_RV64
desc: Temen RV64GC graphical Linux 6.x external tree
EOF
: > "$HERE/Config.in"
: > "$HERE/external.mk"

make -C "$WORK/buildroot-$BR_VER" \
  O="$WORK/build" \
  BR2_EXTERNAL="$HERE" \
  BR2_DEFCONFIG="$HERE/temen_rv64_defconfig" \
  defconfig

make -C "$WORK/build" -j"$(nproc)"
cp "$WORK/build/images/Image" "$OUT/Image"
cp "$WORK/build/images/rootfs.squashfs" "$OUT/rootfs.squashfs"
echo "Built $OUT/Image ($(wc -c < "$OUT/Image") B) + $OUT/rootfs.squashfs ($(wc -c < "$OUT/rootfs.squashfs") B)"
