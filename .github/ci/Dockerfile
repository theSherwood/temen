# Pre-baked CI container image for temen (#3380).
# Bundles pinned system dependencies (LLVM/clang, mingw, Valgrind, lavapipe, mold,
# cargo-nextest, flex/bison, Node + Playwright Chromium) so Linux CI jobs skip per-run
# apt-get / Playwright downloads and avoid Ubuntu mirror flakes (#2946, #3120, #1837).
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl git xz-utils build-essential pkg-config \
      gcc-mingw-w64-x86-64 mold lld valgrind \
      flex bison mesa-vulkan-drivers \
    && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

# Install rustup (no default toolchain; jobs pin exact RUST_STABLE / RUST_NIGHTLY via dtolnay/rust-toolchain).
ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH="/usr/local/cargo/bin:${PATH}"
RUN curl -LsSf https://sh.rustup.rs | sh -s -- -y --default-toolchain none --profile minimal

# Install cargo-nextest (pinned version matching scripts/ci/install-nextest.sh).
ARG NEXTEST_VER=0.9.144
RUN curl -LsSf "https://get.nexte.st/${NEXTEST_VER}/linux" | tar -xz -C /usr/local/bin

# Pre-install Playwright Chromium (pinned version matching ci.yml).
RUN npm install -g playwright@1.56.1 \
    && playwright install --with-deps chromium \
    && rm -rf /var/lib/apt/lists/*
