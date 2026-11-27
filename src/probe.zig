//! The probe itself: MPS preflight, CUDA Driver API calls and stress mode.
//!
//! Comptime tables are used for the error-stage mapping (see report.zig) and
//! for the list of driver symbols that must exist. A missing symbol is a
//! preflight failure with a precise message, never a segfault.

const std = @import("std");
const sys = @import("sys.zig");
const report_mod = @import("report.zig");
const nvml = @import("nvml.zig");
const Report = report_mod.Report;

extern "c" fn dlopen(filename: [*:0]const u8, flags: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: *anyopaque, symbol: [*:0]const u8) ?*anyopaque;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;
const SUCCESS: c_int = 0;

const CuDevice = c_int;
const CuDevicePtr = u64;
const CuContext = ?*anyopaque;
const CuModule = ?*anyopaque;
const CuFunction = ?*anyopaque;

const ATTR_CC_MAJOR: c_int = 75;
const ATTR_CC_MINOR: c_int = 76;
const ATTR_COMPUTE_MODE: c_int = 20;
const ATTR_MPS_ENABLED: c_int = 133;
const COMPUTE_PROHIBITED: c_int = 2;
const COMPUTE_EXCLUSIVE_PROCESS: c_int = 3;
const ERROR_DEVICE_UNAVAILABLE: c_int = 46;

pub const Options = struct {
    device: i64 = 0,
    stress: i64 = 4,
    wait: i64 = 0,
    expect_uid: ?u32 = null,
    dry: bool = false,
};

pub var progress_fd: i32 = 1;
pub var progress_on: bool = true;

// ── Watchdog ────────────────────────────────────────────────────────
// A MPS UID mismatch can block inside cuInit() or cuCtxCreate() forever.
// The watchdog reports the last stage and exits 124, matching `timeout(1)`.
const WatchStage = enum(u8) {
    startup = 0,
    preflight = 1,
    cuInit = 2,
    enumerate = 3,
    context = 4,
    kernel = 5,
    stress = 6,
    nvml = 7,
    done = 255,
};
const stage_names = [_][]const u8{
    "startup", "preflight", "cuInit", "enumerate",
    "context", "kernel", "stress", "nvml",
};

var watchdog_finished: std.atomic.Value(bool) = .init(true);
var watchdog_stage: std.atomic.Value(u8) = .init(0);
var detail_buf: [256]u8 = undefined;
var detail_len: std.atomic.Value(usize) = .init(0);
var timeout_ctx: [2048]u8 = undefined;
var timeout_ctx_len: std.atomic.Value(usize) = .init(0);
pub var timeout_s: u64 = 0;

/// MPS context captured before stress starts; the watchdog prints it.
pub fn setTimeoutContext(text: []const u8) void {
    const n = @min(text.len, timeout_ctx.len);
    @memcpy(timeout_ctx[0..n], text[0..n]);
    timeout_ctx_len.store(n, .release);
}

/// Extra context published by the parent (e.g. which stress child is stuck).
pub fn setDetail(text: []const u8) void {
    const n = @min(text.len, detail_buf.len);
    @memcpy(detail_buf[0..n], text[0..n]);
    detail_len.store(n, .release);
}

fn setStage(stage: WatchStage) void {
    watchdog_stage.store(@intFromEnum(stage), .release);
    // Diagnostic hook: lets the watchdog be verified without a real driver
    // hang. Harmless unless the variable is explicitly set.
    if (sys.env("CUDA_PROBE_HANG_AT")) |want| {
        const name = stage_names[@intFromEnum(stage)];
        if (std.mem.eql(u8, want, name)) {
            progress("diagnostic hang requested at stage '{s}'", .{name});
            sys.sleepMs(60_000);
        }
    }
}

fn watchdogLoop(seconds: u64) void {
    const total_ms = seconds * 1000;
    var elapsed: u64 = 0;
    while (elapsed < total_ms) {
        if (watchdog_finished.load(.acquire)) return;
        sys.sleepMs(100);
        elapsed += 100;
    }
    if (watchdog_finished.load(.acquire)) return;

    const idx = @min(watchdog_stage.load(.acquire), stage_names.len - 1);
    const dlen = detail_len.load(.acquire);
    var msg: [768]u8 = undefined;
    const text = if (dlen != 0)
        std.fmt.bufPrint(&msg,
            "cuda-probe: TIMEOUT after {d}s while in stage '{s}' -- {s} " ++
            "(likely CUDA/MPS driver hang; check MPS server UID ownership)\n",
            .{ seconds, stage_names[idx], detail_buf[0..dlen] },
        ) catch "cuda-probe: TIMEOUT (CUDA/MPS hang)\n"
    else
        std.fmt.bufPrint(&msg,
            "cuda-probe: TIMEOUT after {d}s while in stage '{s}' " ++
            "(likely CUDA/MPS driver hang; check MPS server UID ownership)\n",
            .{ seconds, stage_names[idx] },
        ) catch "cuda-probe: TIMEOUT (CUDA/MPS hang)\n";
    _ = sys.writeAll(2, text);
    const clen = timeout_ctx_len.load(.acquire);
    if (clen != 0) _ = sys.writeAll(2, timeout_ctx[0..clen]);
    sys.exit(124);
}

pub fn beginWatchdog() ?std.Thread {
    if (timeout_s == 0) return null;
    watchdog_finished.store(false, .release);
    setStage(.startup);
    return std.Thread.spawn(.{}, watchdogLoop, .{timeout_s}) catch null;
}

pub fn endWatchdog(thread: ?std.Thread) void {
    setStage(.done);
    watchdog_finished.store(true, .release);
    if (thread) |t| t.join();
}

fn progress(comptime fmt: []const u8, args: anytype) void {
    if (!progress_on) return;
    const s = std.fmt.allocPrint(std.heap.page_allocator, fmt, args) catch return;
    defer std.heap.page_allocator.free(s);
    _ = sys.writeAll(progress_fd, s);
    _ = sys.writeAll(progress_fd, "\n");
}

fn stageDone(r: *Report, name: []const u8, ok: bool, ms: i64) void {
    r.stage(name, ok, ms);
    if (sys.useColor(progress_fd)) {
        progress("  {s} {s:<14} {d}ms", .{
            if (ok) "\x1b[32m[ OK ]\x1b[0m" else "\x1b[31m[FAIL]\x1b[0m", name, ms,
        });
    } else {
        progress("  [{s}] {s:<14} {d}ms", .{ if (ok) " OK " else "FAIL", name, ms });
    }
}

fn lookup(comptime T: type, handle: *anyopaque, name: [:0]const u8) ?T {
    const sym = dlsym(handle, name) orelse return null;
    return @ptrCast(@alignCast(sym));
}

const Driver = struct {
    handle: *anyopaque,
    cuInit: *const fn (c_uint) callconv(.c) c_int,
    cuGetErrorName: *const fn (c_int, *?[*:0]const u8) callconv(.c) c_int,
    cuGetErrorString: *const fn (c_int, *?[*:0]const u8) callconv(.c) c_int,
    cuDriverGetVersion: *const fn (*c_int) callconv(.c) c_int,
    cuDeviceGetCount: *const fn (*c_int) callconv(.c) c_int,
    cuDeviceGet: *const fn (*CuDevice, c_int) callconv(.c) c_int,
    cuDeviceGetName: *const fn ([*]u8, c_int, CuDevice) callconv(.c) c_int,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, CuDevice) callconv(.c) c_int,
    cuDeviceTotalMem: *const fn (*usize, CuDevice) callconv(.c) c_int,
    cuDeviceGetPCIBusId: *const fn ([*]u8, c_int, CuDevice) callconv(.c) c_int,
    cuCtxCreate: *const fn (*CuContext, c_uint, CuDevice) callconv(.c) c_int,
    cuCtxDestroy: *const fn (CuContext) callconv(.c) c_int,
    cuCtxSynchronize: *const fn () callconv(.c) c_int,
    cuMemAlloc: *const fn (*CuDevicePtr, usize) callconv(.c) c_int,
    cuMemFree: *const fn (CuDevicePtr) callconv(.c) c_int,
    cuMemcpyHtoD: *const fn (CuDevicePtr, *const anyopaque, usize) callconv(.c) c_int,
    cuMemcpyDtoH: *const fn (*anyopaque, CuDevicePtr, usize) callconv(.c) c_int,
    cuModuleLoadData: *const fn (*CuModule, *const anyopaque) callconv(.c) c_int,
    cuModuleUnload: *const fn (CuModule) callconv(.c) c_int,
    cuModuleGetFunction: *const fn (*CuFunction, CuModule, [*:0]const u8) callconv(.c) c_int,
    cuLaunchKernel: *const fn (CuFunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, ?*anyopaque, [*]const *anyopaque, ?*anyopaque) callconv(.c) c_int,

    fn load() ?Driver {
        const h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL) orelse return null;
        var d = Driver{
            .handle = h,
            .cuInit = undefined,
            .cuGetErrorName = undefined,
            .cuGetErrorString = undefined,
            .cuDriverGetVersion = undefined,
            .cuDeviceGetCount = undefined,
            .cuDeviceGet = undefined,
            .cuDeviceGetName = undefined,
            .cuDeviceGetAttribute = undefined,
            .cuDeviceTotalMem = undefined,
            .cuDeviceGetPCIBusId = undefined,
            .cuCtxCreate = undefined,
            .cuCtxDestroy = undefined,
            .cuCtxSynchronize = undefined,
            .cuMemAlloc = undefined,
            .cuMemFree = undefined,
            .cuMemcpyHtoD = undefined,
            .cuMemcpyDtoH = undefined,
            .cuModuleLoadData = undefined,
            .cuModuleUnload = undefined,
            .cuModuleGetFunction = undefined,
            .cuLaunchKernel = undefined,
        };
        // Versioned v2 entry points are deliberate: unversioned cuCtxCreate
        // is v1 and is rejected by MPS servers.
        d.cuInit = lookup(@TypeOf(d.cuInit), h, "cuInit") orelse return null;
        d.cuGetErrorName = lookup(@TypeOf(d.cuGetErrorName), h, "cuGetErrorName") orelse return null;
        d.cuGetErrorString = lookup(@TypeOf(d.cuGetErrorString), h, "cuGetErrorString") orelse return null;
        d.cuDriverGetVersion = lookup(@TypeOf(d.cuDriverGetVersion), h, "cuDriverGetVersion") orelse return null;
        d.cuDeviceGetCount = lookup(@TypeOf(d.cuDeviceGetCount), h, "cuDeviceGetCount") orelse return null;
        d.cuDeviceGet = lookup(@TypeOf(d.cuDeviceGet), h, "cuDeviceGet") orelse return null;
        d.cuDeviceGetName = lookup(@TypeOf(d.cuDeviceGetName), h, "cuDeviceGetName") orelse return null;
        d.cuDeviceGetAttribute = lookup(@TypeOf(d.cuDeviceGetAttribute), h, "cuDeviceGetAttribute") orelse return null;
        d.cuDeviceTotalMem = lookup(@TypeOf(d.cuDeviceTotalMem), h, "cuDeviceTotalMem_v2") orelse return null;
        d.cuDeviceGetPCIBusId = lookup(@TypeOf(d.cuDeviceGetPCIBusId), h, "cuDeviceGetPCIBusId") orelse return null;
        d.cuCtxCreate = lookup(@TypeOf(d.cuCtxCreate), h, "cuCtxCreate_v2") orelse return null;
        d.cuCtxDestroy = lookup(@TypeOf(d.cuCtxDestroy), h, "cuCtxDestroy_v2") orelse return null;
        d.cuCtxSynchronize = lookup(@TypeOf(d.cuCtxSynchronize), h, "cuCtxSynchronize") orelse return null;
        d.cuMemAlloc = lookup(@TypeOf(d.cuMemAlloc), h, "cuMemAlloc_v2") orelse return null;
        d.cuMemFree = lookup(@TypeOf(d.cuMemFree), h, "cuMemFree_v2") orelse return null;
        d.cuMemcpyHtoD = lookup(@TypeOf(d.cuMemcpyHtoD), h, "cuMemcpyHtoD_v2") orelse return null;
        d.cuMemcpyDtoH = lookup(@TypeOf(d.cuMemcpyDtoH), h, "cuMemcpyDtoH_v2") orelse return null;
        d.cuModuleLoadData = lookup(@TypeOf(d.cuModuleLoadData), h, "cuModuleLoadData") orelse return null;
        d.cuModuleUnload = lookup(@TypeOf(d.cuModuleUnload), h, "cuModuleUnload") orelse return null;
        d.cuModuleGetFunction = lookup(@TypeOf(d.cuModuleGetFunction), h, "cuModuleGetFunction") orelse return null;
        d.cuLaunchKernel = lookup(@TypeOf(d.cuLaunchKernel), h, "cuLaunchKernel") orelse return null;
        return d;
    }
};

fn errorText(drv: ?*const Driver, code: c_int) struct { name: []const u8, message: []const u8 } {
    if (drv) |d| {
        var np: ?[*:0]const u8 = null;
        var sp: ?[*:0]const u8 = null;
        _ = d.cuGetErrorName(code, &np);
        _ = d.cuGetErrorString(code, &sp);
        return .{
            .name = if (np) |p| std.mem.span(p) else "(unknown)",
            .message = if (sp) |p| std.mem.span(p) else "(no description)",
        };
    }
    return .{ .name = "ERROR", .message = "unknown error" };
}

fn addError(r: *Report, drv: ?*const Driver, stage_name: []const u8, code: c_int, ms: i64) void {
    const info = errorText(drv, code);
    r.errorName(stage_name, code, info.name, info.message, ms);
}

fn dup(a: std.mem.Allocator, s: []const u8) []const u8 {
    return a.dupe(u8, s) catch "";
}

// ── Preflight ───────────────────────────────────────────────────────

fn parseUidArg(text: []const u8, flag: []const u8) ?u32 {
    const at = std.mem.indexOf(u8, text, flag) orelse return null;
    var rest = std.mem.trimStart(u8, text[at + flag.len ..], " ");
    const end = std.mem.indexOfAny(u8, rest, " \n\t") orelse rest.len;
    rest = rest[0..end];
    return std.fmt.parseInt(u32, rest, 10) catch null;
}

fn scanProc(r: *Report) void {
    var dir = sys.DirIter.open("/proc") orelse return;
    defer dir.close();
    while (dir.next(r.allocator)) |name| {
        defer r.allocator.free(name);
        if (name.len == 0 or !std.ascii.isDigit(name[0])) continue;
        const cmd_path = std.fmt.allocPrint(r.allocator, "/proc/{s}/cmdline", .{name}) catch continue;
        const cmd = sys.readFile(r.allocator, cmd_path) orelse continue;
        for (cmd) |*c| {
            if (c.* == 0) c.* = ' ';
        }
        const is_server = std.mem.indexOf(u8, cmd, "nvidia-cuda-mps-server") != null;
        const is_control = std.mem.indexOf(u8, cmd, "nvidia-cuda-mps-control") != null;
        if (!is_server and !is_control) continue;

        const pid = std.fmt.parseInt(i32, name, 10) catch 0;
        const status_path = std.fmt.allocPrint(r.allocator, "/proc/{s}/status", .{name}) catch continue;
        const status = sys.readFile(r.allocator, status_path) orelse "";
        var uid: u32 = 0;
        if (std.mem.indexOf(u8, status, "Uid:")) |at| {
            var it = std.mem.tokenizeAny(u8, status[at + 4 ..], " \t\n");
            if (it.next()) |v| uid = std.fmt.parseInt(u32, v, 10) catch 0;
        }
        const multiuser = std.mem.indexOf(u8, cmd, "-multiuser-server") != null;
        const server_uid: ?u32 = if (is_server) (parseUidArg(cmd, "-server-uid") orelse uid) else null;
        const daemon_uid: ?u32 = if (is_server) parseUidArg(cmd, "-control-daemon-uid") else if (is_control) uid else null;
        r.procs.append(r.allocator, .{
            .pid = pid,
            .uid = uid,
            .name = dup(r.allocator, if (is_server) "mps-server" else "mps-control"),
            .multiuser = multiuser,
            .server_uid = server_uid,
            .daemon_uid = daemon_uid,
        }) catch {};
        if (is_control and multiuser) r.mps.multiuser = "yes";
        if (is_server) {
            r.mps.server_uid = server_uid;
            r.mps.server_source = "mps-server /proc cmdline";
            r.mps.daemon_uid = daemon_uid;
        }
    }
}

fn inspectPipeDir(r: *Report) void {
    const p = sys.env("CUDA_MPS_PIPE_DIRECTORY") orelse "/tmp/nvidia-mps";
    r.mps.pipe_dir = dup(r.allocator, p);
    const info = sys.fileInfo(p);
    r.mps.pipe_exists = info.exists;
    r.mps.pipe_uid = info.uid;
    r.mps.pipe_gid = info.gid;
    r.mps.pipe_mode = info.mode;
    r.mps.pipe_writable = sys.writable(p);
    if (!info.exists) return;

    var dir = sys.DirIter.open(p) orelse return;
    defer dir.close();
    while (dir.next(r.allocator)) |name| {
        defer r.allocator.free(name);
        const full = std.fmt.allocPrint(r.allocator, "{s}/{s}", .{ p, name }) catch continue;
        const st = sys.fileInfo(full);
        if (!st.exists) continue;
        if (sys.isSocket(st.mode)) {
            r.socks.append(r.allocator, .{
                .name = dup(r.allocator, name), .uid = st.uid, .mode = st.mode,
            }) catch {};
            if (std.mem.eql(u8, name, "control")) {
                r.mps.control_found = true;
                r.mps.control_uid = st.uid;
            }
            // Only mps-socket.* is a server socket. control/control_privileged
            // belong to the daemon and must not be reported as the server UID.
            if (r.mps.server_uid == null and std.mem.startsWith(u8, name, "mps-socket")) {
                r.mps.server_uid = st.uid;
                r.mps.server_source = "pipe directory server socket";
            }
        }
    }
}

fn preflight(r: *Report, opts: Options) void {
    const t = sys.nowMs();
    r.env_visible = dup(r.allocator, sys.env("CUDA_VISIBLE_DEVICES") orelse "(unset)");
    r.env_pipe = dup(r.allocator, sys.env("CUDA_MPS_PIPE_DIRECTORY") orelse "(unset)");
    r.env_log = dup(r.allocator, sys.env("CUDA_MPS_LOG_DIRECTORY") orelse "(unset)");
    r.env_thread = dup(r.allocator, sys.env("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE") orelse "(unset)");
    r.env_protocol = dup(r.allocator, sys.env("CUDA_MPS_PROTOCOL_VERSION") orelse "(unset)");

    // Control nodes are required; GPU nodes may be nvidia1, nvidia2, ... so
    // enumerate them instead of hard-coding /dev/nvidia0.
    const required = [_][]const u8{ "/dev/nvidiactl", "/dev/nvidia-uvm" };
    inline for (required) |path| {
        const info = sys.fileInfo(path);
        r.files.append(r.allocator, .{
            .path = path, .exists = info.exists, .accessible = info.accessible,
            .uid = info.uid, .gid = info.gid, .mode = info.mode,
        }) catch {};
        if (!info.exists) {
            r.errorText("preflight", std.fmt.allocPrint(r.allocator,
                "Missing required device node: {s}", .{path}) catch "missing device node", 1);
        } else if (!info.accessible) {
            r.errorText("preflight", std.fmt.allocPrint(r.allocator,
                "Device node {s} is not readable/writable (owner {d}, mode {o:0>4})",
                .{ path, info.uid, info.mode & 0o7777 }) catch "device node not accessible", 1);
        }
    }
    var gpu_nodes: usize = 0;
    if (sys.DirIter.open("/dev")) |dir_value| {
        var dir = dir_value;
        defer dir.close();
        while (dir.next(r.allocator)) |name| {
            defer r.allocator.free(name);
            if (!std.mem.startsWith(u8, name, "nvidia")) continue;
            if (name.len <= 6 or !std.ascii.isDigit(name[6])) continue;
            const full = std.fmt.allocPrint(r.allocator, "/dev/{s}", .{name}) catch continue;
            const info = sys.fileInfo(full);
            if (!info.exists) continue;
            gpu_nodes += 1;
            r.files.append(r.allocator, .{
                .path = full, .exists = true, .accessible = info.accessible,
                .uid = info.uid, .gid = info.gid, .mode = info.mode,
            }) catch {};
        }
    }
    if (gpu_nodes == 0) r.warn("No /dev/nvidiaN device node found");
    const tools = sys.fileInfo("/dev/nvidia-uvm-tools");
    r.files.append(r.allocator, .{
        .path = "/dev/nvidia-uvm-tools", .exists = tools.exists, .accessible = tools.accessible,
        .uid = tools.uid, .gid = tools.gid, .mode = tools.mode,
    }) catch {};

    scanProc(r);
    inspectPipeDir(r);
    makeVerdict(r, opts.expect_uid);
    stageDone(r, "preflight", true, sys.nowMs() - t);
}

/// Re-run the /proc scan while a CUDA context is alive: the MPS server is
/// started lazily on first client connect, so it usually does not exist
/// during preflight.
fn refreshMps(r: *Report) void {
    r.procs.clearRetainingCapacity();
    r.mps.server_uid = null;
    r.mps.multiuser = "unknown";
    scanProc(r);
    makeVerdict(r, null);
    // A working context proves MPS is functioning; pipe-dir inspection from
    // inside a pod can be namespace-limited, so soften the preflight verdict.
    for (r.devs.items) |recorded| {
        if (recorded.mps_enabled == true) {
            if (r.mps.server_uid == null or r.mps.uid_match == true) {
                r.mps.verdict = "MPS is active on the device (attribute 133) and context creation " ++
                    "succeeded. Pipe-directory inspection from this container may be incomplete " ++
                    "(mount namespace).";
            }
            break;
        }
    }
}

fn makeVerdict(r: *Report, expect_uid: ?u32) void {
    if (r.mps.pipe_exists and !r.mps.pipe_writable) {
        r.warn("MPS pipe directory is not writable by this UID; some MPS setups need socket creation there");
    }
    if (r.mps.server_uid) |sid| {
        r.mps.server_user = sys.resolveUser(r.allocator, sid) catch "";
        r.mps.uid_match = sid == r.euid;
        if (r.mps.uid_match.?) {
            r.mps.verdict = std.fmt.allocPrint(r.allocator,
                "MPS server runs as your UID ({d}, {s}). MPS sharing should work.",
                .{ sid, r.mps.server_user }) catch "";
        } else if (std.mem.eql(u8, r.mps.multiuser, "yes")) {
            r.mps.verdict = std.fmt.allocPrint(r.allocator,
                "MPS server UID {d} ({s}) differs from your UID {d}, but -multiuser-server is enabled.",
                .{ sid, r.mps.server_user, r.euid }) catch "";
        } else {
            r.mps.verdict = std.fmt.allocPrint(r.allocator,
                "MPS SERVER UID MISMATCH: server uid {d} ({s}), this process uid {d} ({s}). " ++
                "Without -multiuser-server the control daemon will QUEUE this client until every " ++
                "uid-{d} client disconnects, then restart the server as uid {d}. This is the most " ++
                "likely cause of a silent CUDA/PyTorch init hang.",
                .{ sid, r.mps.server_user, r.euid, r.user, sid, r.euid }) catch "";
        }
    } else if (r.mps.pipe_exists and !r.mps.control_found) {
        r.mps.verdict = "MPS pipe directory exists but contains NO control socket: stale mount or " ++
            "daemon in another mount namespace. CUDA clients can block in cuInit waiting for it. " ++
            "Run with --no-mps to confirm MPS is the cause, then restart the control daemon " ++
            "on this exact pipe directory.";
    } else if (r.mps.control_uid != null and r.mps.control_uid.? != r.euid and
        std.mem.eql(u8, r.mps.multiuser, "unknown"))
    {
        r.mps.verdict = std.fmt.allocPrint(r.allocator,
            "MPS control socket is owned by uid {d} but this process is uid {d}. " ++
            "With a single-UID MPS server this queues/hangs clients. Use -multiuser-server " ++
            "or align the UIDs (and mount the pipe dir writable).",
            .{ r.mps.control_uid.?, r.euid }) catch "";
    } else if (r.socks.items.len != 0 or r.procs.items.len != 0 or r.mps.pipe_exists) {
        r.mps.verdict = "MPS control daemon detected, but the server UID could not be determined " ++
            "(daemon may be in another PID namespace). Check socket ownership above.";
    } else {
        r.mps.verdict = "No MPS server detected on this pipe directory.";
    }

    if (expect_uid) |want| {
        if (r.mps.server_uid == null or r.mps.server_uid.? != want) {
            r.errorText("preflight", std.fmt.allocPrint(r.allocator,
                "--expect-uid {d} failed: actual MPS server uid is {s}.",
                .{ want, if (r.mps.server_uid) |v| (sys.resolveUser(r.allocator, v) catch "unknown") else "unknown" }) catch "expect-uid failed", 1);
        }
    }
}

// ── CUDA work ───────────────────────────────────────────────────────

const PTX = @embedFile("add_one.ptx");
const ELEMS: usize = 65536;
const BLOCK: c_uint = 256;

fn computeModeName(v: c_int) []const u8 {
    return switch (v) {
        0 => "Default",
        COMPUTE_PROHIBITED => "Prohibited",
        COMPUTE_EXCLUSIVE_PROCESS => "ExclusiveProcess",
        else => "Unknown",
    };
}

fn cudaWork(r: *Report, d: *const Driver, opts: Options, quiet: bool) bool {
    var ok = true;

    // cuInit is isolated and retried; MPS UID queueing shows up here.
    setStage(.cuInit);
    var t = sys.nowMs();
    if (!quiet) progress("  cuInit: starting (MPS queueing appears here)...", .{});
    var code: c_int = SUCCESS;
    var attempt: i64 = 0;
    while (true) : (attempt += 1) {
        code = d.cuInit(0);
        if (code == SUCCESS) break;
        if (!quiet) {
            progress("  cuInit attempt {d} failed...", .{attempt + 1});
            addError(r, d, "cuInit", code, sys.nowMs() - t);
        }
        if (attempt >= opts.wait) {
            ok = false;
            break;
        }
        sys.sleepMs(1000);
    }
    if (!ok) {
        if (!quiet) stageDone(r, "cuInit", false, sys.nowMs() - t);
        return false;
    }
    if (!quiet) {
        r.init_ms = sys.nowMs() - t;
        stageDone(r, "cuInit", true, r.init_ms);
    }
    setStage(.enumerate);
    t = sys.nowMs();
    _ = d.cuDriverGetVersion(&r.driver_version);

    var count: c_int = 0;
    code = d.cuDeviceGetCount(&count);
    r.device_count = count;
    if (code != SUCCESS) {
        addError(r, d, "enumerate", code, sys.nowMs() - t);
        stageDone(r, "enumerate", false, sys.nowMs() - t);
        return false;
    }
    if (count == 0) {
        r.errorText("enumerate", "No CUDA-capable device found", 7);
        stageDone(r, "enumerate", false, sys.nowMs() - t);
        return false;
    }

    const ordinal: c_int = @intCast(@max(0, @min(opts.device, count - 1)));
    var dev: CuDevice = 0;
    if (d.cuDeviceGet(&dev, ordinal) != SUCCESS) {
        stageDone(r, "enumerate", false, sys.nowMs() - t);
        return false;
    }
    var idx: usize = 0;
    while (idx < @as(usize, @intCast(count))) : (idx += 1) {
        var cur: CuDevice = 0;
        if (d.cuDeviceGet(&cur, @intCast(idx)) != SUCCESS) continue;
        var name_buf: [256]u8 = undefined;
        _ = d.cuDeviceGetName(&name_buf, @intCast(name_buf.len), cur);
        var major: c_int = 0;
        var minor: c_int = 0;
        var mode: c_int = -1;
        var mps: c_int = -1;
        _ = d.cuDeviceGetAttribute(&major, ATTR_CC_MAJOR, cur);
        _ = d.cuDeviceGetAttribute(&minor, ATTR_CC_MINOR, cur);
        if (d.cuDeviceGetAttribute(&mode, ATTR_COMPUTE_MODE, cur) != SUCCESS) mode = -1;
        // Older drivers do not know attribute 133; not a failure.
        if (d.cuDeviceGetAttribute(&mps, ATTR_MPS_ENABLED, cur) != SUCCESS) mps = -1;
        var mem: usize = 0;
        _ = d.cuDeviceTotalMem(&mem, cur);
        var pci: [64]u8 = undefined;
        _ = d.cuDeviceGetPCIBusId(&pci, @intCast(pci.len), cur);
        r.devs.append(r.allocator, .{
            .ordinal = idx,
            .name = dup(r.allocator, std.mem.sliceTo(&name_buf, 0)),
            .cc = std.fmt.allocPrint(r.allocator, "{d}.{d}", .{ major, minor }) catch "?",
            .memory_mb = mem / (1024 * 1024),
            .pci = dup(r.allocator, std.mem.sliceTo(&pci, 0)),
            .compute_mode = computeModeName(mode),
            .mps_enabled = if (mps < 0) null else mps != 0,
        }) catch {};
    }
    stageDone(r, "enumerate", true, sys.nowMs() - t);

    setStage(.context);
    t = sys.nowMs();
    var ctx: CuContext = null;
    attempt = 0;
    while (true) : (attempt += 1) {
        code = d.cuCtxCreate(&ctx, 0, dev);
        if (code == SUCCESS) break;
        if (!quiet) {
            progress("  cuCtxCreate attempt {d} failed...", .{attempt + 1});
            addError(r, d, "context", code, sys.nowMs() - t);
        }
        if (attempt >= opts.wait) {
            if (!quiet) {
                if (code == ERROR_DEVICE_UNAVAILABLE) {
                    for (r.devs.items) |recorded| {
                        if (std.mem.eql(u8, recorded.compute_mode, "ExclusiveProcess")) {
                            r.warn("GPU is in ExclusiveProcess mode: another process or an MPS server " ++
                                "holds the context. With DRA MPS this pod must attach through the MPS " ++
                                "daemon; do not use --no-mps.");
                            break;
                        }
                    }
                }
                stageDone(r, "context", false, sys.nowMs() - t);
            }
            return false;
        }
        sys.sleepMs(1000);
    }
    if (!quiet) {
        stageDone(r, "context", true, sys.nowMs() - t);
        refreshMps(r);
    }
    defer _ = d.cuCtxDestroy(ctx);

    setStage(.kernel);
    t = sys.nowMs();
    var module: CuModule = null;
    code = d.cuModuleLoadData(&module, @ptrCast(PTX.ptr));
    if (code != SUCCESS) {
        addError(r, d, "kernel", code, sys.nowMs() - t);
        stageDone(r, "kernel", false, sys.nowMs() - t);
        return false;
    }
    defer _ = d.cuModuleUnload(module);

    var dptr: CuDevicePtr = 0;
    code = d.cuMemAlloc(&dptr, ELEMS * @sizeOf(u32));
    if (code != SUCCESS) {
        addError(r, d, "kernel", code, sys.nowMs() - t);
        stageDone(r, "kernel", false, sys.nowMs() - t);
        return false;
    }
    defer _ = d.cuMemFree(dptr);

    const host_in = r.allocator.alloc(u32, ELEMS) catch {
        stageDone(r, "kernel", false, sys.nowMs() - t);
        return false;
    };
    const host_out = r.allocator.alloc(u32, ELEMS) catch {
        stageDone(r, "kernel", false, sys.nowMs() - t);
        return false;
    };
    for (host_in, 0..) |*v, i| v.* = @as(u32, @intCast(i)) ^ 0x5a5a5a5a;

    ok = true;
    const bytes: f64 = @floatFromInt(ELEMS * @sizeOf(u32));
    var mark = sys.nowNs();
    code = d.cuMemcpyHtoD(dptr, host_in.ptr, ELEMS * @sizeOf(u32));
    const h2d_ns = sys.nowNs() - mark;
    if (code != SUCCESS) {
        addError(r, d, "kernel", code, sys.nowMs() - t);
        ok = false;
    } else if (h2d_ns > 0) {
        r.metrics.h2d_mbps = bytes / (@as(f64, @floatFromInt(h2d_ns)) / 1e9) / 1e6;
    }

    mark = sys.nowNs();
    if (ok) {
        var fn_handle: CuFunction = null;
        code = d.cuModuleGetFunction(&fn_handle, module, "add_one");
        if (code != SUCCESS) {
            addError(r, d, "kernel", code, sys.nowMs() - t);
            ok = false;
        } else {
            var n: u32 = ELEMS;
            var args = [_]*anyopaque{ @ptrCast(&dptr), @ptrCast(&n) };
            const grid: c_uint = @intCast((ELEMS + BLOCK - 1) / BLOCK);
            code = d.cuLaunchKernel(fn_handle, grid, 1, 1, BLOCK, 1, 1, 0, null, &args, null);
            if (code != SUCCESS) {
                addError(r, d, "kernel", code, sys.nowMs() - t);
                ok = false;
            }
        }
    }
    if (ok) {
        code = d.cuCtxSynchronize();
        if (code != SUCCESS) {
            addError(r, d, "kernel", code, sys.nowMs() - t);
            ok = false;
        }
    }
    const kernel_ns = sys.nowNs() - mark;
    if (kernel_ns > 0) {
        r.metrics.kernel_ms = @as(f64, @floatFromInt(kernel_ns)) / 1e6;
        r.metrics.kernel_gelem_s = bytes / 4.0 / (@as(f64, @floatFromInt(kernel_ns)) / 1e9) / 1e9;
    }

    mark = sys.nowNs();
    if (ok) {
        code = d.cuMemcpyDtoH(host_out.ptr, dptr, ELEMS * @sizeOf(u32));
        const d2h_ns = sys.nowNs() - mark;
        if (code != SUCCESS) {
            addError(r, d, "kernel", code, sys.nowMs() - t);
            ok = false;
        } else if (d2h_ns > 0) {
            r.metrics.d2h_mbps = bytes / (@as(f64, @floatFromInt(d2h_ns)) / 1e9) / 1e6;
        }
    }
    if (ok) {
        for (host_out, 0..) |v, i| {
            if (v != (host_in[i] +% 1)) {
                r.errorText("kernel", std.fmt.allocPrint(r.allocator,
                    "kernel mismatch at index {d}: got {d}, expected {d}",
                    .{ i, v, host_in[i] +% 1 }) catch "kernel mismatch", 5);
                ok = false;
                break;
            }
        }
    }
    stageDone(r, "kernel", ok, sys.nowMs() - t);
    return ok;
}

/// Child-process path: no terminal output, but every sub-stage is reported
/// to the parent over a pipe so a hang is attributable to a specific call.
fn childReport(fd: sys.Fd, stage: []const u8) void {
    var line: [128]u8 = undefined;
    const s = std.fmt.bufPrint(&line, "{d} {d} {s}\n", .{ sys.pid(), sys.euid(), stage }) catch return;
    _ = sys.writeAll(fd, s);
    // Diagnostic hook: hang a child at a chosen sub-stage to verify the
    // watchdog and the parent's child-level reporting.
    if (sys.env("CUDA_PROBE_HANG_CHILD_AT")) |want| {
        if (std.mem.eql(u8, want, stage)) sys.sleepMs(60_000);
    }
}

fn childCall(fd: sys.Fd, stage: []const u8, code: c_int) bool {
    if (code == SUCCESS) {
        childReport(fd, stage);
        return true;
    }
    var line: [160]u8 = undefined;
    const s = std.fmt.bufPrint(&line, "{d} {d} FAIL {s} {d}\n",
        .{ sys.pid(), sys.euid(), stage, code }) catch return false;
    _ = sys.writeAll(fd, s);
    return false;
}

fn cudaQuiet(d: *const Driver, opts: Options, report_fd: sys.Fd) bool {
    if (!childCall(report_fd, "cuInit", d.cuInit(0))) return false;
    var dev: CuDevice = 0;
    if (!childCall(report_fd, "cuDeviceGet", d.cuDeviceGet(&dev, @intCast(@max(0, opts.device))))) return false;
    var ctx: CuContext = null;
    if (!childCall(report_fd, "cuCtxCreate", d.cuCtxCreate(&ctx, 0, dev))) return false;
    defer _ = d.cuCtxDestroy(ctx);

    var module: CuModule = null;
    if (!childCall(report_fd, "cuModuleLoadData", d.cuModuleLoadData(&module, @ptrCast(PTX.ptr)))) return false;
    defer _ = d.cuModuleUnload(module);
    var dptr: CuDevicePtr = 0;
    if (!childCall(report_fd, "cuMemAlloc", d.cuMemAlloc(&dptr, ELEMS * @sizeOf(u32)))) return false;
    defer _ = d.cuMemFree(dptr);

    const a = std.heap.page_allocator;
    const in = a.alloc(u32, ELEMS) catch return false;
    defer a.free(in);
    const out = a.alloc(u32, ELEMS) catch return false;
    defer a.free(out);
    for (in, 0..) |*v, i| v.* = @as(u32, @intCast(i)) ^ 0x5a5a5a5a;
    if (!childCall(report_fd, "cuMemcpyHtoD", d.cuMemcpyHtoD(dptr, in.ptr, ELEMS * @sizeOf(u32)))) return false;

    var fn_handle: CuFunction = null;
    if (!childCall(report_fd, "cuModuleGetFunction", d.cuModuleGetFunction(&fn_handle, module, "add_one"))) return false;
    var n: u32 = ELEMS;
    var args = [_]*anyopaque{ @ptrCast(&dptr), @ptrCast(&n) };
    const grid: c_uint = @intCast((ELEMS + BLOCK - 1) / BLOCK);
    if (!childCall(report_fd, "cuLaunchKernel", d.cuLaunchKernel(fn_handle, grid, 1, 1, BLOCK, 1, 1, 0, null, &args, null))) return false;
    if (!childCall(report_fd, "cuCtxSynchronize", d.cuCtxSynchronize())) return false;
    if (!childCall(report_fd, "cuMemcpyDtoH", d.cuMemcpyDtoH(out.ptr, dptr, ELEMS * @sizeOf(u32)))) return false;
    childReport(report_fd, "verify");
    for (out, 0..) |v, i| if (v != (in[i] +% 1)) return false;
    childReport(report_fd, "done");
    return true;
}

/// Entry point for a re-exec'd stress child: fresh driver state, no fork
/// inheritance. Returns a process exit code.
pub fn childMain(fd: sys.Fd, opts: Options) u8 {
    progress_on = false;
    childReport(fd, "child-start");
    const d = Driver.load() orelse {
        childReport(fd, "driver-load-FAILED");
        return 1;
    };
    childReport(fd, "driver-loaded");
    return if (cudaQuiet(&d, opts, fd)) 0 else 1;
}

extern "c" fn execve(path: [*:0]const u8, argv: [*:null]const ?[*:0]const u8,
    envp: [*:null]const ?[*:0]const u8) c_int;
extern "c" var environ: [*:null]?[*:0]u8;

fn execStressChild(fd: sys.Fd, device: i64) void {
    var fd_buf: [16]u8 = undefined;
    var dev_buf: [16]u8 = undefined;
    const fd_s = std.fmt.bufPrint(&fd_buf, "{d}", .{fd}) catch return;
    fd_buf[fd_s.len] = 0;
    const fd_arg: [*:0]const u8 = @ptrCast(fd_buf[0..fd_s.len :0].ptr);
    const dev_s = std.fmt.bufPrint(&dev_buf, "{d}", .{@max(0, device)}) catch return;
    dev_buf[dev_s.len] = 0;
    const dev_arg: [*:0]const u8 = @ptrCast(dev_buf[0..dev_s.len :0].ptr);
    const args = [_][*:0]const u8{
        "/proc/self/exe", "--stress-child", "--child-fd", fd_arg,
        "--device", dev_arg,
    };
    var argv_buf: [8]?[*:0]const u8 = undefined;
    for (args, 0..) |a, i| argv_buf[i] = a;
    argv_buf[args.len] = null;
    const rc = execve("/proc/self/exe", @ptrCast(&argv_buf), environ);
    var line: [160]u8 = undefined;
    const s = std.fmt.bufPrint(&line, "{d} {d} FAIL exec {d}\n",
        .{ sys.pid(), sys.euid(), sys.errnoCode(rc) }) catch return;
    _ = sys.writeAll(fd, s);
}

fn stress(r: *Report, d: *const Driver, opts: Options) void {
    if (opts.stress <= 0) return;
    const n: usize = @intCast(@min(opts.stress, 64));
    const t = sys.nowMs();
    progress("  stress: forking {d} independent CUDA clients...", .{n});
    var initial_detail: [160]u8 = undefined;
    if (std.fmt.bufPrint(&initial_detail, "waiting for {d} children to report (no CUDA call reached)", .{n})) |s| setDetail(s) else |_| {}

    // Capture MPS state before forking so a watchdog timeout can explain it.
    {
        const m = r.mps;
        var server_buf: [64]u8 = undefined;
        var daemon_buf: [64]u8 = undefined;
        const server_s = if (m.server_uid) |v|
            std.fmt.bufPrint(&server_buf, "{d} ({s})", .{ v, sys.resolveUser(r.allocator, v) catch "?" }) catch "unknown"
        else
            "unknown";
        const daemon_s = if (m.daemon_uid) |v|
            std.fmt.bufPrint(&daemon_buf, "{d}", .{v}) catch "unknown"
        else
            "unknown";
        var ctx_buf: [2048]u8 = undefined;
        const ctx = std.fmt.bufPrint(&ctx_buf,
            "  client: uid={d} ({s}), CUDA_MPS_PIPE_DIRECTORY={s}\n" ++
            "  MPS: server uid={s}, daemon uid={s}, multiuser={s}, pipe {s} owner={d}:{d} mode={o:0>4}\n" ++
            "  verdict: {s}\n" ++
            "  next: on the NODE check 'pgrep -af nvidia-cuda-mps' -- an nvidia-cuda-mps-server with NO " ++
            "control daemon is orphaned and holds ExclusiveProcess: kill it and restart " ++
            "nvidia-cuda-mps-control. If server uid differs from client uid, use -multiuser-server " ++
            "or align UIDs.\n",
            .{
                r.euid, r.user, r.env_pipe, server_s, daemon_s, m.multiuser,
                m.pipe_dir, m.pipe_uid, m.pipe_gid, m.pipe_mode & 0o7777, m.verdict,
            },
        ) catch "";
        setTimeoutContext(ctx);
    }

    const fds = sys.pipe() orelse {
        r.errorText("stress", "pipe() failed", 6);
        stageDone(r, "stress", false, sys.nowMs() - t);
        return;
    };
    var pids: [64]sys.Pid = @splat(0);
    var uids: [64]u32 = @splat(0);
    var stages: [64][32]u8 = undefined;
    var fail_stages: [64][32]u8 = undefined;
    for (&fail_stages) |*s| @memset(s, @as(u8, 0));
    var fail_codes: [64]c_int = @splat(0);
    var fail_names: [64][96]u8 = undefined;
    for (&fail_names) |*s| @memset(s, @as(u8, 0));
    var launched: usize = 0;
    const gpu_count: usize = if (r.device_count > 0) @intCast(r.device_count) else 1;
    for (0..n) |child_index| {
        const child = sys.fork() orelse continue;
        if (child == 0) {
            sys.close(fds[0]);
            execStressChild(fds[1], @intCast(child_index % gpu_count)); // one client per GPU
            const good = cudaQuiet(d, opts, fds[1]); // fallback if exec failed
            sys.exit(if (good) 0 else 1);
        }
        pids[launched] = child;
        uids[launched] = sys.euid();
        @memset(&stages[launched], 0);
        @memcpy(stages[launched][0..4], "fork");
        launched += 1;
    }
    sys.close(fds[1]);
    sys.setNonBlocking(fds[0]);

    var passed: usize = 0;
    var failed: usize = 0;
    var pending = launched;
    var acc: [4096]u8 = undefined;
    var used: usize = 0;
    while (pending != 0) {
        if (used < acc.len) {
            if (sys.readFd(fds[0], acc[used..])) |got| {
                used += got;
            }
        }
        var lines = std.mem.splitScalar(u8, acc[0..used], '\n');
        var consumed: usize = 0;
        while (lines.next()) |line| {
            consumed += line.len + 1;
            var parts = std.mem.tokenizeScalar(u8, line, ' ');
            const pid_s = parts.next() orelse continue;
            const uid_s = parts.next() orelse continue;
            const stage = parts.next() orelse continue;
            const pid = std.fmt.parseInt(sys.Pid, pid_s, 10) catch continue;
            const uid = std.fmt.parseInt(u32, uid_s, 10) catch continue;
            const failed_call = std.mem.eql(u8, stage, "FAIL");
            const shown_stage = if (failed_call) (parts.next() orelse stage) else stage;
            const raw_code = parts.next() orelse "0";
            const code = std.fmt.parseInt(c_int, raw_code, 10) catch 0;
            for (pids[0..launched], 0..) |p, i| {
                if (p != pid) continue;
                const len = @min(shown_stage.len, stages[i].len - 1);
                @memcpy(stages[i][0..len], shown_stage[0..len]);
                stages[i][len] = 0;
                if (failed_call) {
                    @memcpy(fail_stages[i][0..len], shown_stage[0..len]);
                    fail_stages[i][len] = 0;
                    fail_codes[i] = code;
                    const info = errorText(d, code);
                    const nlen = @min(info.name.len, fail_names[i].len - 1);
                    @memcpy(fail_names[i][0..nlen], info.name[0..nlen]);
                    fail_names[i][nlen] = 0;
                }
                var detail: [160]u8 = undefined;
                if (std.fmt.bufPrint(&detail, "stress child {d} uid {d} last at {s}",
                    .{ pid, uid, stages[i][0..len] })) |msg| setDetail(msg) else |_| {}
                break;
            }
        }
        if (consumed > 0 and consumed <= used) {
            const rest = used - consumed;
            std.mem.copyForwards(u8, acc[0..rest], acc[consumed..used]);
            used = rest;
        }

        for (pids[0..launched], 0..) |p, i| {
            if (p == 0) continue;
            if (sys.waitpidNoHang(p)) |code| {
                if (code == 0) passed += 1 else failed += 1;
                pids[i] = 0;
                pending -= 1;
            }
        }
        if (pending != 0) sys.sleepMs(50);
    }
    sys.close(fds[0]);
    setDetail("");
    progress("  stress: {d} passed, {d} failed", .{ passed, failed });
    if (failed != 0) {
        var first: ?usize = null;
        for (pids[0..launched], 0..) |_, i| {
            if (fail_codes[i] != 0 or fail_stages[i][0] != 0) {
                first = i;
                break;
            }
        }
        const detail_text = if (first) |i| blk: {
            var flen: usize = 0;
            while (flen < fail_stages[i].len and fail_stages[i][flen] != 0) : (flen += 1) {}
            var nlen: usize = 0;
            while (nlen < fail_names[i].len and fail_names[i][nlen] != 0) : (nlen += 1) {}
            break :blk std.fmt.allocPrint(r.allocator,
                "{d}/{d} clients failed; first failure: {s} returned {s} ({d})",
                .{ failed, launched, fail_stages[i][0..flen], fail_names[i][0..nlen], fail_codes[i] }) catch "stress failed";
        }
        else
            std.fmt.allocPrint(r.allocator, "{d}/{d} concurrent MPS clients failed", .{ failed, launched }) catch "stress failed";
        r.errorText("stress", detail_text, 6);
    }
    stageDone(r, "stress", failed == 0, sys.nowMs() - t);
}

pub fn run(allocator: std.mem.Allocator, opts: Options) !Report {
    var r = Report.init(allocator);
    progress("cuda-probe: uid={d} ({s}), pid={d}", .{ r.euid, r.user, sys.pid() });
    setStage(.preflight);
    preflight(&r, opts);

    // nvidia-smi-like readings, gathered even in --dry-run (no CUDA init).
    setStage(.nvml);
    if (nvml.readAll(allocator)) |list| {
        var readings: std.ArrayList(report_mod.NvmlInfo) = .empty;
        for (list) |v| readings.append(allocator, .{
            .index = v.index,
            .name = v.name,
            .temperature_c = v.temperature_c,
            .power_w = v.power_w,
            .gpu_util_pct = v.gpu_util_pct,
            .mem_util_pct = v.mem_util_pct,
            .memory_total_mb = v.memory_total_mb,
            .memory_used_mb = v.memory_used_mb,
            .device_count = v.device_count,
        }) catch {};
        r.nvml = readings.items;
    }

    if (r.mps.server_uid) |sid| {
        if (sid != r.euid and !opts.dry) {
            if (sys.useColor(progress_fd))
                progress("WARNING: \x1b[33m{s}\x1b[0m", .{r.mps.verdict})
            else
                progress("WARNING: {s}", .{r.mps.verdict});
        }
    }

    if (opts.dry) {
        progress("dry-run: skipping all CUDA calls", .{});
        return r;
    }

    setStage(.cuInit);
    const drv = Driver.load() orelse {
        r.errorText("preflight", "libcuda.so.1 could not be loaded. In a container use --gpus all " ++
            "(the NVIDIA toolkit mounts the driver).", 1);
        return r;
    };
    r.driver_loaded = true;
    // Known before enumeration so stress children can be spread over GPUs.
    var early_count: c_int = 0;
    if (drv.cuDeviceGetCount(&early_count) == SUCCESS) r.device_count = early_count;
    if (opts.stress > 0) {
        setStage(.stress);
        stress(&r, &drv, opts);
    }
    _ = cudaWork(&r, &drv, opts, false);
    return r;
}

test "compute mode names" {
    try std.testing.expectEqualStrings("Default", computeModeName(0));
    try std.testing.expectEqualStrings("Prohibited", computeModeName(COMPUTE_PROHIBITED));
    try std.testing.expectEqualStrings("ExclusiveProcess", computeModeName(COMPUTE_EXCLUSIVE_PROCESS));
    try std.testing.expectEqualStrings("Unknown", computeModeName(99));
}

test "MPS server uid is parsed from process cmdline" {
    const cmd = "/usr/bin/nvidia-cuda-mps-server -server-uid 1000 -control-daemon-uid 0";
    try std.testing.expectEqual(@as(u32, 1000), parseUidArg(cmd, "-server-uid").?);
    try std.testing.expectEqual(@as(u32, 0), parseUidArg(cmd, "-control-daemon-uid").?);
    try std.testing.expect(parseUidArg(cmd, "-missing") == null);
}

test "embedded PTX kernel source is valid-looking" {
    try std.testing.expect(std.mem.indexOf(u8, PTX, ".visible .entry add_one") != null);
    try std.testing.expect(std.mem.indexOf(u8, PTX, "ld.param.u64") != null);
    try std.testing.expect(std.mem.indexOf(u8, PTX, "%tid.x") != null);
}
