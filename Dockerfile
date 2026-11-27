# syntax=docker/dockerfile:1

# Zig 0.17.1, installed in a small Ubuntu 24.04 builder. The probe links
# libc only for dlopen()/dlsym() and getenv; everything else is raw syscalls.
FROM ubuntu:24.04 AS builder
ARG ZIG_VERSION=0.17.1
RUN apt-get update \
  && apt-get install -y --no-install-recommends curl ca-certificates xz-utils \
  && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL "https://ziglang.org/download/${ZIG_VERSION}/zig-x86_64-linux-${ZIG_VERSION}.tar.xz" \
  | tar -xJ -C /opt \
  && ln -s "/opt/zig-x86_64-linux-${ZIG_VERSION}/zig" /usr/local/bin/zig

WORKDIR /src
COPY build.zig ./
COPY src/ ./src/
RUN zig build

# nvidia-container-toolkit mounts libcuda.so.1, libnvidia-ml.so.1 and the
# /dev/nvidia* nodes. It does not provide a dynamic loader or glibc, so copy
# just those two files
FROM scratch
COPY --from=builder /src/zig-out/bin/cuda-probe /cuda-probe
COPY --from=builder /lib64/ld-linux-x86-64.so.2 /lib64/ld-linux-x86-64.so.2
COPY --from=builder /usr/lib/x86_64-linux-gnu/libc.so.6 /usr/lib/x86_64-linux-gnu/libc.so.6
# libcuda.so.1 and libnvidia-ml.so.1 reference these glibc stubs
COPY --from=builder /usr/lib/x86_64-linux-gnu/libpthread.so.0 /usr/lib/x86_64-linux-gnu/libpthread.so.0
COPY --from=builder /usr/lib/x86_64-linux-gnu/libm.so.6 /usr/lib/x86_64-linux-gnu/libm.so.6
COPY --from=builder /usr/lib/x86_64-linux-gnu/libdl.so.2 /usr/lib/x86_64-linux-gnu/libdl.so.2
COPY --from=builder /usr/lib/x86_64-linux-gnu/librt.so.1 /usr/lib/x86_64-linux-gnu/librt.so.1

ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/nvidia/lib:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu

EXPOSE 8080
ENTRYPOINT ["/cuda-probe"]
CMD ["--service", "--listen", "0.0.0.0", "--port", "8080"]
