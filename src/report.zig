//! Report data model and the two renderers (human text and JSON).
//!
//! JSON is produced by `std.json.Stringify` from a typed mirror of the
//! report, so no hand-written escaping or comma bookkeeping is needed.
//! All strings are owned by the caller's arena, which makes a report cheap
//! to produce and trivial for the service to serialize once and cache.

const std = @import("std");
const sys = @import("sys.zig");

pub const Stage = struct { name: []const u8, ok: bool, ms: i64 };
pub const Err = struct {
    stage: []const u8,
    code: i32,
    name: []const u8,
    message: []const u8,
    ms: i64,
};
pub const FileRec = struct {
    path: []const u8,
    exists: bool,
    accessible: bool,
    uid: u32,
    gid: u32 = 0,
    mode: u16,
};
pub const SockRec = struct { name: []const u8, uid: u32, mode: u16 };
pub const ProcRec = struct {
    pid: i32,
    uid: u32,
    name: []const u8,
    multiuser: bool,
    server_uid: ?u32 = null,
    daemon_uid: ?u32 = null,
};
pub const Dev = struct {
    ordinal: usize,
    name: []const u8,
    cc: []const u8,
    memory_mb: usize,
    pci: []const u8,
    compute_mode: []const u8,
    mps_enabled: ?bool,
};

pub const ServiceStats = struct {
    polls: u64 = 0,
    exit_code: u8 = 1,
    consecutive_failures: u64 = 0,
    uptime_s: f64 = 0,
};

pub const Metrics = struct {
    h2d_mbps: f64 = 0,
    d2h_mbps: f64 = 0,
    kernel_ms: f64 = 0,
    kernel_gelem_s: f64 = 0,
};

/// Optional nvidia-smi-like readings; null when NVML is unavailable.
pub const NvmlInfo = struct {
    index: u32 = 0,
    name: []const u8 = "",
    temperature_c: ?u32 = null,
    power_w: ?f64 = null,
    gpu_util_pct: ?u32 = null,
    mem_util_pct: ?u32 = null,
    memory_total_mb: ?u64 = null,
    memory_used_mb: ?u64 = null,
    device_count: u32 = 0,
};

pub const Mps = struct {
    pipe_dir: []const u8 = "/tmp/nvidia-mps",
    pipe_exists: bool = false,
    pipe_uid: u32 = 0,
    pipe_gid: u32 = 0,
    pipe_mode: u16 = 0,
    pipe_writable: bool = false,
    control_found: bool = false,
    control_uid: ?u32 = null,
    server_uid: ?u32 = null,
    server_user: []const u8 = "",
    server_source: []const u8 = "",
    daemon_uid: ?u32 = null,
    uid_match: ?bool = null,
    multiuser: []const u8 = "unknown",
    verdict: []const u8 = "",
};

pub const Report = struct {
    allocator: std.mem.Allocator,
    stages: std.ArrayList(Stage) = .empty,
    errors: std.ArrayList(Err) = .empty,
    warnings: std.ArrayList([]const u8) = .empty,
    files: std.ArrayList(FileRec) = .empty,
    socks: std.ArrayList(SockRec) = .empty,
    procs: std.ArrayList(ProcRec) = .empty,
    devs: std.ArrayList(Dev) = .empty,

    uid: u32,
    euid: u32,
    gid: u32,
    user: []const u8,

    env_visible: []const u8 = "(unset)",
    env_pipe: []const u8 = "(unset)",
    env_log: []const u8 = "(unset)",
    env_thread: []const u8 = "(unset)",
    env_protocol: []const u8 = "(unset)",

    driver_loaded: bool = false,
    driver_version: i32 = -1,
    device_count: i32 = -1,
    init_ms: i64 = -1,

    mps: Mps = .{},
    metrics: Metrics = .{},
    nvml: []NvmlInfo = &.{},
    service: ?ServiceStats = null,
    exit_code: u8 = 0,

    pub fn init(allocator: std.mem.Allocator) Report {
        return .{
            .allocator = allocator,
            .uid = sys.uid(),
            .euid = sys.euid(),
            .gid = sys.gid(),
            .user = sys.resolveUser(allocator, sys.euid()) catch "",
        };
    }

    pub fn stage(self: *Report, name: []const u8, ok: bool, ms: i64) void {
        self.stages.append(self.allocator, .{ .name = name, .ok = ok, .ms = ms }) catch {};
    }

    pub fn errorName(self: *Report, stage_name: []const u8, code: i32, name: []const u8, message: []const u8, ms: i64) void {
        self.errors.append(self.allocator, .{
            .stage = stage_name, .code = code, .name = name, .message = message, .ms = ms,
        }) catch {};
        const c = exitCodeFor(stage_name);
        if (self.exit_code == 0 and c != 0) self.exit_code = c;
    }

    pub fn errorText(self: *Report, stage_name: []const u8, message: []const u8, code: u8) void {
        self.errorName(stage_name, code, "ERROR", message, -1);
    }

    pub fn warn(self: *Report, message: []const u8) void {
        for (self.warnings.items) |w| {
            if (std.mem.eql(u8, w, message)) return;
        }
        self.warnings.append(self.allocator, message) catch {};
    }
};

pub fn exitCodeFor(stage_name: []const u8) u8 {
    // Comptime table keeps the stage -> exit-code mapping in one place.
    const table = [_]struct { name: []const u8, code: u8 }{
        .{ .name = "preflight", .code = 1 },
        .{ .name = "cuInit", .code = 2 },
        .{ .name = "enumerate", .code = 3 },
        .{ .name = "context", .code = 4 },
        .{ .name = "kernel", .code = 5 },
        .{ .name = "stress", .code = 6 },
    };
    inline for (table) |e| {
        if (std.mem.eql(u8, stage_name, e.name)) return e.code;
    }
    return 1;
}

fn appendFmt(a: std.mem.Allocator, list: *std.ArrayList(u8), comptime fmt: []const u8, args: anytype) !void {
    try list.appendSlice(a, try std.fmt.allocPrint(a, fmt, args));
}

fn modeStr(a: std.mem.Allocator, mode: u16) []const u8 {
    return std.fmt.allocPrint(a, "{o:0>4}", .{mode & 0o7777}) catch "0000";
}

// Typed mirror of the wire format. Stringify uses this struct's comptime
// field names and types, so JSON and the human renderer can never diverge
// on which fields exist.
const JClient = struct { uid: u32, gid: u32, username: []const u8, effective_uid: u32 };
const JEnv = struct {
    CUDA_VISIBLE_DEVICES: []const u8,
    CUDA_MPS_PIPE_DIRECTORY: []const u8,
    CUDA_MPS_LOG_DIRECTORY: []const u8,
    CUDA_MPS_ACTIVE_THREAD_PERCENTAGE: []const u8,
    CUDA_MPS_PROTOCOL_VERSION: []const u8,
};
const JDriver = struct {
    loaded: bool,
    version: i32,
    device_count: i32,
    init_ms: i64,
};
const JFile = struct {
    path: []const u8,
    exists: bool,
    accessible: bool,
    uid: u32,
    gid: u32,
    mode: []const u8,
};
const JDev = struct {
    ordinal: usize,
    name: []const u8,
    cc: []const u8,
    memory_mb: usize,
    pci: []const u8,
    compute_mode: []const u8,
    mps_enabled: ?bool,
};
const JSock = struct { name: []const u8, uid: u32, mode: []const u8 };
const JProc = struct {
    pid: i32,
    uid: u32,
    multiuser: bool,
    name: []const u8,
    server_uid: ?u32,
    daemon_uid: ?u32,
};
const JMps = struct {
    pipe_directory: []const u8,
    pipe_exists: bool,
    pipe_uid: u32,
    pipe_gid: u32,
    pipe_mode: []const u8,
    pipe_writable: bool,
    control_found: bool,
    control_uid: ?u32,
    server_uid: ?u32,
    server_source: []const u8,
    daemon_uid: ?u32,
    server_username: []const u8,
    uid_match: ?bool,
    multiuser_server: []const u8,
    verdict: []const u8,
    sockets: []const JSock,
    processes: []const JProc,
};
const JService = struct {
    polls: u64,
    exit_code: u8,
    consecutive_failures: u64,
    uptime_s: f64,
};
const JMetrics = struct {
    h2d_mbps: f64,
    d2h_mbps: f64,
    kernel_ms: f64,
    kernel_gelem_s: f64,
};
const JNvml = struct {
    index: u32,
    name: []const u8,
    temperature_c: ?u32,
    power_w: ?f64,
    gpu_util_pct: ?u32,
    mem_util_pct: ?u32,
    memory_total_mb: ?u64,
    memory_used_mb: ?u64,
    device_count: u32,
};
const JStage = struct { name: []const u8, ok: bool, ms: i64 };
const JErr = struct { stage: []const u8, name: []const u8, message: []const u8, code: i32, ms: i64 };
const JReport = struct {
    status: []const u8,
    exit_code: u8,
    client: JClient,
    environment: JEnv,
    driver: JDriver,
    device_nodes: []const JFile,
    devices: []const JDev,
    mps: JMps,
    metrics: JMetrics,
    nvml: []const JNvml,
    service: ?JService,
    stages: []const JStage,
    errors: []const JErr,
    warnings: []const []const u8,
};

pub fn toJson(r: *const Report) ![]const u8 {
    const a = r.allocator;
    var files: std.ArrayList(JFile) = .empty;
    for (r.files.items) |f| try files.append(a, .{
        .path = f.path,
        .exists = f.exists,
        .accessible = f.accessible,
        .uid = f.uid,
        .gid = f.gid,
        .mode = modeStr(a, f.mode),
    });
    var devs: std.ArrayList(JDev) = .empty;
    for (r.devs.items) |d| try devs.append(a, .{
        .ordinal = d.ordinal,
        .name = d.name,
        .cc = d.cc,
        .memory_mb = d.memory_mb,
        .pci = d.pci,
        .compute_mode = d.compute_mode,
        .mps_enabled = d.mps_enabled,
    });
    var socks: std.ArrayList(JSock) = .empty;
    for (r.socks.items) |s| try socks.append(a, .{
        .name = s.name, .uid = s.uid, .mode = modeStr(a, s.mode),
    });
    var procs: std.ArrayList(JProc) = .empty;
    for (r.procs.items) |p| try procs.append(a, .{
        .pid = p.pid, .uid = p.uid, .multiuser = p.multiuser, .name = p.name,
        .server_uid = p.server_uid, .daemon_uid = p.daemon_uid,
    });
    var stages: std.ArrayList(JStage) = .empty;
    for (r.stages.items) |s| try stages.append(a, .{
        .name = s.name, .ok = s.ok, .ms = s.ms,
    });
    var errors: std.ArrayList(JErr) = .empty;
    for (r.errors.items) |e| try errors.append(a, .{
        .stage = e.stage, .name = e.name, .message = e.message,
        .code = e.code, .ms = e.ms,
    });
    var nvml_list: std.ArrayList(JNvml) = .empty;
    for (r.nvml) |n| try nvml_list.append(a, .{
        .index = n.index,
        .name = n.name,
        .temperature_c = n.temperature_c,
        .power_w = n.power_w,
        .gpu_util_pct = n.gpu_util_pct,
        .mem_util_pct = n.mem_util_pct,
        .memory_total_mb = n.memory_total_mb,
        .memory_used_mb = n.memory_used_mb,
        .device_count = n.device_count,
    });

    const m = r.mps;
    const jr = JReport{
        .status = if (r.exit_code == 0) "pass" else "fail",
        .exit_code = r.exit_code,
        .client = .{
            .uid = r.uid, .gid = r.gid, .username = r.user, .effective_uid = r.euid,
        },
        .environment = .{
            .CUDA_VISIBLE_DEVICES = r.env_visible,
            .CUDA_MPS_PIPE_DIRECTORY = r.env_pipe,
            .CUDA_MPS_LOG_DIRECTORY = r.env_log,
            .CUDA_MPS_ACTIVE_THREAD_PERCENTAGE = r.env_thread,
            .CUDA_MPS_PROTOCOL_VERSION = r.env_protocol,
        },
        .driver = .{
            .loaded = r.driver_loaded,
            .version = r.driver_version,
            .device_count = r.device_count,
            .init_ms = r.init_ms,
        },
        .device_nodes = files.items,
        .devices = devs.items,
        .mps = .{
            .pipe_directory = m.pipe_dir,
            .pipe_exists = m.pipe_exists,
            .pipe_uid = m.pipe_uid,
            .pipe_gid = m.pipe_gid,
            .pipe_mode = modeStr(a, m.pipe_mode),
            .pipe_writable = m.pipe_writable,
            .control_found = m.control_found,
            .control_uid = m.control_uid,
            .server_uid = m.server_uid,
            .server_source = m.server_source,
            .daemon_uid = m.daemon_uid,
            .server_username = m.server_user,
            .uid_match = m.uid_match,
            .multiuser_server = m.multiuser,
            .verdict = m.verdict,
            .sockets = socks.items,
            .processes = procs.items,
        },
        .metrics = .{
            .h2d_mbps = r.metrics.h2d_mbps,
            .d2h_mbps = r.metrics.d2h_mbps,
            .kernel_ms = r.metrics.kernel_ms,
            .kernel_gelem_s = r.metrics.kernel_gelem_s,
        },
        .nvml = nvml_list.items,
        .service = if (r.service) |v| .{
            .polls = v.polls,
            .exit_code = v.exit_code,
            .consecutive_failures = v.consecutive_failures,
            .uptime_s = v.uptime_s,
        } else null,
        .stages = stages.items,
        .errors = errors.items,
        .warnings = r.warnings.items,
    };
    return std.json.Stringify.valueAlloc(a, jr, .{ .whitespace = .indent_2 });
}

fn renderPlain(r: *const Report) ![]const u8 {
    const a = r.allocator;
    var out: std.ArrayList(u8) = .empty;
    try appendFmt(a, &out, "client: uid={d} ({s}) gid={d}\n", .{ r.uid, r.user, r.gid });
    try out.appendSlice(a,
        "environment:\n" ++
        "  CUDA_VISIBLE_DEVICES              = ");
    try appendFmt(a, &out, "{s}\n  CUDA_MPS_PIPE_DIRECTORY           = {s}\n" ++
        "  CUDA_MPS_LOG_DIRECTORY            = {s}\n" ++
        "  CUDA_MPS_ACTIVE_THREAD_PERCENTAGE = {s}\n" ++
        "  CUDA_MPS_PROTOCOL_VERSION         = {s}\n", .{
        r.env_visible, r.env_pipe, r.env_log, r.env_thread, r.env_protocol,
    });
    try appendFmt(a, &out, "driver: {s}\n", .{if (r.driver_loaded) "libcuda.so.1 loaded" else "NOT LOADED"});
    if (r.driver_version >= 0)
        try appendFmt(a, &out, "  driver version = {d}.{d}\n", .{ @divTrunc(r.driver_version, 1000), @divTrunc(@mod(r.driver_version, 1000), 10) });

    try out.appendSlice(a, "device nodes:\n");
    for (r.files.items) |f| {
        try appendFmt(a, &out, "  {s:<24} owner={d:<5} mode={o:0>4} {s}\n", .{
            f.path, f.uid, f.mode & 0o7777,
            if (!f.exists) "MISSING" else if (f.accessible) "ok" else "NO ACCESS",
        });
    }

    const m = r.mps;
    try out.appendSlice(a, "MPS:\n");
    try appendFmt(a, &out, "  pipe directory    = {s} ({s})\n", .{ m.pipe_dir, if (m.pipe_exists) "present" else "absent" });
    if (m.pipe_exists)
        try appendFmt(a, &out, "  pipe dir owner    = uid {d} gid {d} mode {o:0>4} writable={s}\n", .{
            m.pipe_uid, m.pipe_gid, m.pipe_mode & 0o7777, if (m.pipe_writable) "yes" else "NO",
        });
    if (m.control_uid) |uid|
        try appendFmt(a, &out, "  control socket    = owner uid {d}\n", .{uid});
    for (r.socks.items) |s|
        try appendFmt(a, &out, "  socket            = {s} owner uid {d} mode {o:0>4}\n", .{ s.name, s.uid, s.mode & 0o7777 });
    for (r.procs.items) |p|
        try appendFmt(a, &out, "  process           = {s} pid {d} uid {d}{s}\n", .{
            p.name, p.pid, p.uid, if (p.multiuser) " [multiuser-server]" else "",
        });
    try out.appendSlice(a, "  server uid        = ");
    if (m.server_uid) |v| try appendFmt(a, &out, "{d} ({s})\n", .{ v, m.server_user }) else try out.appendSlice(a, "unknown\n");
    if (m.server_source.len != 0) try appendFmt(a, &out, "  server uid source = {s}\n", .{m.server_source});
    try appendFmt(a, &out, "  client uid        = {d} ({s})\n", .{ r.euid, r.user });
    try out.appendSlice(a, "  uid match         = ");
    if (m.uid_match) |v| try out.appendSlice(a, if (v) "yes\n" else "NO\n") else try out.appendSlice(a, "unknown\n");
    try appendFmt(a, &out, "  multiuser-server  = {s}\n  VERDICT: {s}\n", .{ m.multiuser, m.verdict });

    try out.appendSlice(a, "devices:\n");
    for (r.devs.items) |d| {
        const mps: []const u8 = if (d.mps_enabled) |v| if (v) "yes" else "no" else "unknown";
        try appendFmt(a, &out, "  [{d}] {s:<48} CC {s}  mem {d}MB  PCI {s}  mode={s}  MPS={s}\n", .{
            d.ordinal, d.name, d.cc, d.memory_mb, d.pci, d.compute_mode, mps,
        });
    }
    try out.appendSlice(a, "throughput:\n");
    try appendFmt(a, &out, "  host->device : {d:.1} MB/s\n  device->host : {d:.1} MB/s\n" ++
        "  kernel       : {d:.3} ms  ({d:.2} Gelem/s)\n", .{
        r.metrics.h2d_mbps, r.metrics.d2h_mbps, r.metrics.kernel_ms, r.metrics.kernel_gelem_s,
    });
    if (r.nvml.len != 0) {
        try out.appendSlice(a, "nvml:\n");
        for (r.nvml) |v| {
            try appendFmt(a, &out, "  [{d}] {s}\n", .{ v.index, v.name });
            if (v.temperature_c) |x| try appendFmt(a, &out, "    temperature : {d} C\n", .{x});
            if (v.power_w) |x| try appendFmt(a, &out, "    power       : {d:.1} W\n", .{x});
            if (v.gpu_util_pct) |x| try appendFmt(a, &out, "    gpu util    : {d}%\n", .{x});
            if (v.mem_util_pct) |x| try appendFmt(a, &out, "    mem util    : {d}%\n", .{x});
            if (v.memory_used_mb) |x| try appendFmt(a, &out, "    vram used   : {d} MB", .{x});
            if (v.memory_total_mb) |x| try appendFmt(a, &out, " / {d} MB\n", .{x}) else try out.append(a, '\n');
        }
    }
    try out.appendSlice(a, "stages:\n");
    for (r.stages.items) |s|
        try appendFmt(a, &out, "  [{s}] {s:<14} {d}ms\n", .{ if (s.ok) " OK " else "FAIL", s.name, s.ms });
    if (r.errors.items.len != 0) {
        try out.appendSlice(a, "errors:\n");
        for (r.errors.items) |e|
            try appendFmt(a, &out, "  {s}: {s} ({d}) -- {s}\n", .{ e.stage, e.name, e.code, e.message });
    }
    if (r.warnings.items.len != 0) {
        try out.appendSlice(a, "warnings:\n");
        for (r.warnings.items) |w|
            try appendFmt(a, &out, "  - {s}\n", .{w});
    }
    try appendFmt(a, &out, "result: {s} (exit {d})\n", .{ if (r.exit_code == 0) "PASS" else "FAIL", r.exit_code });
    return out.items;
}

// ANSI styles, applied only when stdout is interactive (see sys.useColor).
const Style = struct {
    const reset = "\x1b[0m";
    const bold = "\x1b[1m";
    const cyan = "\x1b[36m";
    const green = "\x1b[32m";
    const red = "\x1b[31m";
    const yellow = "\x1b[33m";
};

fn styled(a: std.mem.Allocator, list: *std.ArrayList(u8), code: []const u8, text: []const u8) !void {
    try list.appendSlice(a, code);
    try list.appendSlice(a, text);
    try list.appendSlice(a, Style.reset);
}

/// Lightweight line-based colorizer: the plain renderer stays readable and
/// testable, and colors never leak into JSON, HTTP responses or pipes.
pub fn toHuman(r: *const Report, color: bool) ![]const u8 {
    const plain = try renderPlain(r);
    if (!color) return plain;
    const a = r.allocator;
    var out: std.ArrayList(u8) = .empty;
    var lines = std.mem.splitScalar(u8, plain, '\n');
    while (lines.next()) |line| {
        if (line.len == 0) {
            try out.append(a, '\n');
            continue;
        }
        if (std.mem.indexOf(u8, line, "[ OK ]") != null) {
            try styled(a, &out, Style.green, line);
        } else if (std.mem.indexOf(u8, line, "[FAIL]") != null) {
            try styled(a, &out, Style.red, line);
        } else if (std.mem.startsWith(u8, line, "result: PASS")) {
            try styled(a, &out, Style.bold ++ Style.green, line);
        } else if (std.mem.startsWith(u8, line, "result: FAIL")) {
            try styled(a, &out, Style.bold ++ Style.red, line);
        } else if (std.mem.startsWith(u8, line, "  VERDICT:")) {
            if (std.mem.indexOf(u8, line, "MISMATCH") != null or
                std.mem.indexOf(u8, line, "could not") != null)
                try styled(a, &out, Style.yellow, line)
            else if (std.mem.indexOf(u8, line, "should work") != null)
                try styled(a, &out, Style.green, line)
            else
                try out.appendSlice(a, line);
        } else if (line[0] != ' ' and line[line.len - 1] == ':') {
            try styled(a, &out, Style.bold ++ Style.cyan, line);
        } else if (std.mem.indexOf(u8, line, "MISSING") != null or
            std.mem.indexOf(u8, line, "NO ACCESS") != null or
            std.mem.indexOf(u8, line, "= NO") != null)
        {
            try styled(a, &out, Style.red, line);
        } else {
            try out.appendSlice(a, line);
        }
        try out.append(a, '\n');
    }
    return out.items;
}

/// Prometheus text exposition (0.0.4). Generated once per poll and cached.
pub fn toPrometheus(r: *const Report) ![]const u8 {
    const a = r.allocator;
    var out: std.ArrayList(u8) = .empty;
    const add = struct {
        fn f(alloc: std.mem.Allocator, list: *std.ArrayList(u8), comptime fmt: []const u8, args: anytype) !void {
            try appendFmt(alloc, list, fmt, args);
        }
    }.f;

    try out.appendSlice(a,
        "# HELP cuda_probe_status Last probe passed (1) or failed (0).\n" ++
        "# TYPE cuda_probe_status gauge\n");
    try add(a, &out, "cuda_probe_status {d}\n", .{@intFromBool(r.exit_code == 0)});
    try add(a, &out, "cuda_probe_exit_code {d}\n", .{r.exit_code});
    try add(a, &out, "cuda_probe_client_uid {d}\n", .{r.euid});
    try add(a, &out, "cuda_probe_driver_version {d}\n", .{r.driver_version});
    try add(a, &out, "cuda_probe_device_count {d}\n", .{r.device_count});
    try add(a, &out, "cuda_probe_init_ms {d}\n", .{r.init_ms});
    try add(a, &out, "cuda_probe_errors_total {d}\n", .{r.errors.items.len});
    try add(a, &out, "cuda_probe_warnings_total {d}\n", .{r.warnings.items.len});
    if (r.service) |s| {
        try add(a, &out, "cuda_probe_polls_total {d}\n", .{s.polls});
        try add(a, &out, "cuda_probe_consecutive_failures {d}\n", .{s.consecutive_failures});
        try add(a, &out, "cuda_probe_uptime_seconds {d:.3}\n", .{s.uptime_s});
    }

    try out.appendSlice(a,
        "# HELP cuda_probe_stage_ok Stage succeeded (1) or failed (0).\n" ++
        "# TYPE cuda_probe_stage_ok gauge\n");
    for (r.stages.items) |s| {
        try add(a, &out, "cuda_probe_stage_ok{{stage=\"{s}\"}} {d}\n", .{ s.name, @intFromBool(s.ok) });
    }
    try out.appendSlice(a,
        "# HELP cuda_probe_stage_duration_ms Stage duration in milliseconds.\n" ++
        "# TYPE cuda_probe_stage_duration_ms gauge\n");
    for (r.stages.items) |s| {
        try add(a, &out, "cuda_probe_stage_duration_ms{{stage=\"{s}\"}} {d}\n", .{ s.name, s.ms });
    }

    try out.appendSlice(a,
        "# HELP cuda_probe_mps_server_uid UID owning the MPS server, -1 when unknown.\n" ++
        "# TYPE cuda_probe_mps_server_uid gauge\n");
    try add(a, &out, "cuda_probe_mps_server_uid {d}\n", .{
        if (r.mps.server_uid) |v| @as(i64, @intCast(v)) else -1,
    });
    try add(a, &out, "cuda_probe_mps_uid_match {d}\n", .{
        if (r.mps.uid_match) |v| @as(i32, @intFromBool(v)) else -1,
    });
    try add(a, &out, "cuda_probe_mps_control_found {d}\n", .{@intFromBool(r.mps.control_found)});
    try add(a, &out, "cuda_probe_mps_pipe_writable {d}\n", .{@intFromBool(r.mps.pipe_writable)});

    try add(a, &out, "cuda_probe_h2d_mbps {d:.3}\n", .{r.metrics.h2d_mbps});
    try add(a, &out, "cuda_probe_d2h_mbps {d:.3}\n", .{r.metrics.d2h_mbps});
    try add(a, &out, "cuda_probe_kernel_ms {d:.6}\n", .{r.metrics.kernel_ms});
    try add(a, &out, "cuda_probe_kernel_gelem_s {d:.3}\n", .{r.metrics.kernel_gelem_s});

    for (r.nvml) |n| {
        const label = std.fmt.allocPrint(a, "{{gpu=\"{d}\"}}", .{n.index}) catch continue;
        if (n.temperature_c) |v| try add(a, &out, "cuda_probe_gpu_temperature_celsius{s} {d}\n", .{ label, v });
        if (n.power_w) |v| try add(a, &out, "cuda_probe_gpu_power_watts{s} {d:.3}\n", .{ label, v });
        if (n.gpu_util_pct) |v| try add(a, &out, "cuda_probe_gpu_utilization_percent{s} {d}\n", .{ label, v });
        if (n.mem_util_pct) |v| try add(a, &out, "cuda_probe_gpu_memory_utilization_percent{s} {d}\n", .{ label, v });
        if (n.memory_used_mb) |v| try add(a, &out, "cuda_probe_gpu_memory_used_bytes{s} {d}\n", .{ label, v * 1024 * 1024 });
        if (n.memory_total_mb) |v| try add(a, &out, "cuda_probe_gpu_memory_total_bytes{s} {d}\n", .{ label, v * 1024 * 1024 });
    }
    return out.items;
}

test "Prometheus exposition has core metrics" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var r = Report.init(a);
    r.exit_code = 0;
    r.stage("cuInit", true, 7);
    var readings = [_]NvmlInfo{.{ .index = 0, .temperature_c = 42 }};
    r.nvml = readings[0..];
    const text = try toPrometheus(&r);
    try std.testing.expect(std.mem.indexOf(u8, text, "cuda_probe_status 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "cuda_probe_stage_ok{stage=\"cuInit\"} 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "cuda_probe_gpu_temperature_celsius{gpu=\"0\"} 42") != null);
}

test "JSON escapes quotes and control characters" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var r = Report.init(a);
    r.mps.verdict = "he said \"hi\"\n\t\\done";
    const j = try toJson(&r);
    try std.testing.expect(std.mem.indexOf(u8, j, "\\\"hi\\\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, j, "\\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, j, "\\t") != null);
    try std.testing.expect(std.mem.indexOf(u8, j, "\\\\done") != null);
}

test "human renderer reports status and metrics" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var r = Report.init(a);
    r.metrics.h2d_mbps = 123.5;
    const h = try toHuman(&r, false);
    try std.testing.expect(std.mem.indexOf(u8, h, "result: PASS") != null);
    try std.testing.expect(std.mem.indexOf(u8, h, "host->device : 123.5 MB/s") != null);
}

test "stage exit-code mapping" {
    try std.testing.expectEqual(@as(u8, 2), exitCodeFor("cuInit"));
    try std.testing.expectEqual(@as(u8, 5), exitCodeFor("kernel"));
    try std.testing.expectEqual(@as(u8, 1), exitCodeFor("whatever"));
}
