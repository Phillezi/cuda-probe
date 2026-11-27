# cuda-probe

A small, fast CUDA / CUDA MPS health probe written in Zig. It answers the
question PyTorch will not: **which exact step of CUDA initialization failed,
and why**. No Python, no PyTorch, no `libcudart` - only `libcuda.so.1`, loaded
at runtime. A one-shot check takes milliseconds.

## Why it exists

`nvidia-smi` can show an MPS server and a healthy-looking GPU while a CUDA
client hangs forever at `torch.cuda.is_available()`, with no error. The usual
cause is MPS daemon state:

- The MPS control daemon serves one server per UNIX UID.
- If a client with a different UID connects, the daemon queues it until the
  current server's clients disconnect, then restarts the server as that UID.
- If those clients are long-lived, the new client blocks inside `cuInit()`.

Other common failures are a stale MPS pipe directory, a daemon in another
mount namespace, wrong ownership/permissions on the shared pipe, or an
orphaned server holding an `ExclusiveProcess` GPU.

`cuda-probe` makes all of that visible: it reports MPS server/daemon UIDs,
socket and pipe ownership, `CUDA_*` environment variables, device state,
decoded CUDA errors, and exactly which stage stalled. It can also run the
whole check under a watchdog and name the stuck stage.

## Build and test

```sh
zig build                 # ReleaseSafe, stripped
zig build -Dfast          # ReleaseFast
zig build test            # unit tests + fuzz seeds
zig build test --fuzz     # coverage-guided fuzzing
```

## One-shot checks

```sh
./zig-out/bin/cuda-probe
./zig-out/bin/cuda-probe --json
./zig-out/bin/cuda-probe --dry-run --expect-uid 1000
```

Terminal output is clean (no banner) and colorized only on interactive
terminals; `NO_COLOR` and `TERM=dumb` disable colors. JSON is always plain.

The watchdog prints the last stage and exits 124, matching `timeout(1)`:

```sh
./zig-out/bin/cuda-probe --timeout 15
CUDA_PROBE_HANG_AT=cuInit ./zig-out/bin/cuda-probe --timeout 2   # exits 124
```

| Flag | Meaning |
| --- | --- |
| `--json`, `-j` | one JSON report on stdout (progress on stderr) |
| `--dry-run` | preflight + MPS ownership only, zero CUDA calls |
| `--device N`, `-d` | compute check on device N (default 0) |
| `--stress N`, `-s` | fork N concurrent CUDA clients (default 4, `0` off) |
| `--wait N`, `-w` | retry `cuInit`/`cuCtxCreate` N times, 1s apart |
| `--expect-uid N` | fail unless the MPS server is owned by uid N |
| `--timeout N`, `-t` | watchdog; abort after N seconds (default 30, `0` disables) |
| `--no-mps` | point `CUDA_MPS_PIPE_DIRECTORY` at an empty dir to isolate MPS |
| `--service` | run as a polling service with an HTTP endpoint |
| `--interval N` | seconds between polls (default 60) |
| `--listen ADDR` | HTTP bind address (default 127.0.0.1) |
| `--port N` | HTTP port (default 9111) |
| `--workers N` | HTTP workers (default 1) |

Environment fallbacks: `CUDA_PROBE_INTERVAL`, `CUDA_PROBE_LISTEN`,
`CUDA_PROBE_PORT`, `CUDA_PROBE_WORKERS`, `CUDA_PROBE_STRESS`,
`CUDA_PROBE_TIMEOUT`.

Exit codes: `0` pass, `1` preflight, `2` cuInit, `3` enumerate, `4` context,
`5` kernel, `6` stress, `7` no CUDA device.

## Service mode

```sh
./zig-out/bin/cuda-probe --service --listen 0.0.0.0 --port 8080
```

A poller thread runs the probe; the HTTP thread only serves the cached result,
so a stalled MPS client cannot make the endpoint unresponsive. Defaults are
deliberately lean: 1 worker, 60-second polls, no stress children unless
`--stress` is explicitly set.

| Endpoint | Response |
| --- | --- |
| `GET /` | self-contained dashboard, auto-refreshes every 5s |
| `GET /json` | latest full report as JSON |
| `GET /text` | latest report as human-readable text |
| `GET /metrics` | Prometheus text exposition (0.0.4) |
| `GET /healthz` | liveness: always 200 while the HTTP service is up |
| `GET /stats` | poll count, exit code, consecutive failures, uptime |

`/healthz` is a liveness probe only. MPS/CUDA failures are data in `/json`,
not a reason to mark the process unhealthy. Cached responses support
`Last-Modified` / `If-Modified-Since` and return 304 when unchanged.

Every collected value is in the JSON: client identity, `CUDA_*` environment,
device-node ownership, device attributes, timings, MPS pipe/socket ownership,
MPS processes, verdict, throughput, per-GPU NVML readings, stages, errors and
warnings. Prometheus metrics carry a `{gpu="N"}` label for per-GPU readings.

The HTTP hot path is allocation-free: a seqlock cache, stack-built responses
and HTTP/1.1 keep-alive. `--workers N` opts into `SO_REUSEPORT` scaling.

## What is checked

- Preflight: UID/GID, CUDA environment, `/dev/nvidia*` nodes, MPS pipe
  directory, socket owners and MPS processes.
- `cuInit(0)` and `cuCtxCreate`: isolated, timed, retried, with errors decoded
  by `cuGetErrorName` / `cuGetErrorString`.
- All CUDA devices: name, compute capability, VRAM, PCI bus ID, compute mode,
  `CU_DEVICE_ATTRIBUTE_MPS_ENABLED` (133).
- End-to-end compute: an embedded PTX `add_one` kernel over 65536 values,
  verified element by element.
- Throughput: host/device copy bandwidth, kernel time and element throughput.
- Optional NVML readings per GPU: temperature, power, utilization, VRAM.
- Light MPS stress: children re-exec themselves for clean CUDA state and are
  spread across available GPUs.

## Container

The multi-stage Dockerfile installs Zig in a builder image and copies only the
binary, loader and required glibc libraries into a scratch image. The NVIDIA
container toolkit supplies `libcuda.so.1`, `libnvidia-ml.so.1` and the device
nodes at runtime. The image defaults to service mode on `0.0.0.0:8080`.

```sh
docker build -t cuda-probe:latest .

# one-shot
docker run --rm --gpus all cuda-probe:latest --json

# service (default), with the HTTP endpoint exposed
docker run --rm --gpus all -p 8080:8080 cuda-probe:latest

# test a host-side MPS daemon by sharing its pipe directory
docker run --rm --gpus all \
  -v /tmp/nvidia-mps:/tmp/nvidia-mps \
  -e CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps \
  cuda-probe:latest --json
```

## Troubleshooting MPS

- **Hang in `cuInit`, even with `--stress 0`**: run
  `cuda-probe --stress 0 --no-mps --timeout 15`. If that passes, MPS is the
  cause. Check:
  - pipe directory exists but has no `control` socket: stale mount or daemon
    in another mount namespace; restart `nvidia-cuda-mps-control` on that
    exact directory;
  - pipe directory owned by another UID and not writable: fix volume ownership,
    `fsGroup`, or enable `-multiuser-server`;
  - control socket owned by another UID: align UIDs or use `-multiuser-server`.
  JSON fields `control_found`, `control_uid`, `pipe_writable` and `server_uid`
  make this explicit.
- **Hang in `stress`**: the watchdog prints the stuck child's PID, UID and last
  CUDA call (`child-start`, `driver-loaded`, `cuInit`, `cuCtxCreate`, ...).
  Run with `--stress 0` to isolate the parent path.
- **`CUDA_ERROR_DEVICE_UNAVAILABLE (46)` with `--no-mps`**: the GPU is in
  `ExclusiveProcess` mode and an MPS server holds it. Do not bypass MPS for the
  real workload; fix the daemon/pipe setup instead.
- If `echo ps | nvidia-cuda-mps-control` blocks, the daemon itself is stuck.
  Restart the daemon pod/process and clear any orphaned
  `nvidia-cuda-mps-server` that still holds the GPU.
