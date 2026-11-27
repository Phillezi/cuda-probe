//! Comptime-driven command-line parsing, in the style of zash/cli.zig.
//!
//! Every flag is declared once in a comptime table. Parsing, lookup, help
//! text and environment fallbacks all iterate that table at comptime, so
//! adding a flag requires no other edits.

const std = @import("std");

pub const Flag = struct {
    long: []const u8,
    short: ?u8 = null,
    takes_value: bool = false,
    env: ?[]const u8 = null,
    default: ?[]const u8 = null,
    summary: []const u8,
};

pub const flags = [_]Flag{
    .{ .long = "json", .short = 'j', .summary = "emit one JSON report on stdout" },
    .{ .long = "dry-run", .summary = "preflight + MPS ownership only, no CUDA calls" },
    .{ .long = "device", .short = 'd', .takes_value = true, .default = "0", .summary = "compute check on device N" },
    .{ .long = "stress", .short = 's', .takes_value = true, .default = "4", .env = "CUDA_PROBE_STRESS", .summary = "fork N concurrent CUDA clients (0 disables)" },
    .{ .long = "wait", .short = 'w', .takes_value = true, .default = "0", .summary = "retry cuInit/cuCtxCreate N times, 1s apart" },
    .{ .long = "expect-uid", .takes_value = true, .summary = "fail unless the MPS server is owned by uid N" },
    .{ .long = "timeout", .short = 't', .takes_value = true, .default = "30", .env = "CUDA_PROBE_TIMEOUT", .summary = "abort after N seconds, naming the stuck stage (0 disables)" },
    .{ .long = "service", .summary = "run as a polling service with an HTTP endpoint", .env = "CUDA_PROBE_SERVICE" },
    .{ .long = "interval", .takes_value = true, .default = "60", .env = "CUDA_PROBE_INTERVAL", .summary = "seconds between polls in service mode" },
    .{ .long = "listen", .takes_value = true, .default = "127.0.0.1", .env = "CUDA_PROBE_LISTEN", .summary = "HTTP bind address in service mode" },
    .{ .long = "port", .takes_value = true, .default = "9111", .env = "CUDA_PROBE_PORT", .summary = "HTTP port in service mode" },
    .{ .long = "workers", .takes_value = true, .default = "1", .env = "CUDA_PROBE_WORKERS", .summary = "SO_REUSEPORT HTTP workers (1 is the low-resource default)" },
    .{ .long = "help", .short = 'h', .summary = "show this help" },
    .{ .long = "version", .summary = "print version" },
    .{ .long = "no-mps", .summary = "point CUDA_MPS_PIPE_DIRECTORY at an empty dir (diagnostic)" },
    .{ .long = "stress-child", .summary = "internal: run one stress client" },
    .{ .long = "child-fd", .takes_value = true, .summary = "internal: report pipe fd" },
};

pub const Parsed = struct {
    values: [flags.len]?[]const u8 = @splat(null),
    present: [flags.len]bool = @splat(false),
    /// True only when the flag came from argv (not env/default).
    explicit: [flags.len]bool = @splat(false),

    pub fn isSet(self: *const Parsed, comptime name: []const u8) bool {
        return self.present[index(name)];
    }

    pub fn isExplicit(self: *const Parsed, comptime name: []const u8) bool {
        return self.explicit[index(name)];
    }

    pub fn get(self: *const Parsed, comptime name: []const u8) []const u8 {
        return self.values[index(name)] orelse "";
    }

    pub fn getInt(self: *const Parsed, comptime name: []const u8, fallback: i64) i64 {
        const v = self.get(name);
        if (v.len == 0) return fallback;
        return std.fmt.parseInt(i64, v, 10) catch fallback;
    }
};

pub const Result = union(enum) {
    ok: Parsed,
    err: []const u8,
};

pub fn index(comptime name: []const u8) usize {
    inline for (flags, 0..) |f, i| {
        if (comptime std.mem.eql(u8, name, f.long)) return i;
    }
    @compileError("unknown flag: " ++ name);
}

fn indexLong(name: []const u8) ?usize {
    inline for (flags, 0..) |f, i| {
        if (std.mem.eql(u8, name, f.long)) return i;
    }
    return null;
}

fn indexShort(c: u8) ?usize {
    inline for (flags, 0..) |f, i| {
        if (f.short != null and f.short.? == c) return i;
    }
    return null;
}

fn put(parsed: *Parsed, idx: usize, value: ?[]const u8) void {
    parsed.present[idx] = true;
    if (value) |v| parsed.values[idx] = v;
}

/// Environment fallbacks are applied at comptime: only flags that declare
/// an `env` key consult the process environment.
fn applyEnv(parsed: *Parsed, env: *const fn ([]const u8) ?[]const u8) void {
    inline for (flags, 0..) |f, i| {
        // Explicit CLI values win; env only fills unset flags, then defaults.
        if (!parsed.present[i]) {
            if (f.env) |key| {
                if (env(key)) |v| {
                    if (v.len > 0) {
                    put(parsed, i, v);
                    parsed.explicit[i] = true;
                }
                }
            }
        }
        if (!parsed.present[i]) {
            if (f.default) |d| put(parsed, i, d);
        }
    }
}

pub fn parse(
    allocator: std.mem.Allocator,
    argv: []const []const u8,
    env: *const fn ([]const u8) ?[]const u8,
) !Result {
    var parsed = Parsed{};
    var positional_only = false;
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const tok = argv[i];
        if (positional_only or tok.len < 2 or tok[0] != '-') continue;
        if (std.mem.eql(u8, tok, "--")) {
            positional_only = true;
            continue;
        }
        if (std.mem.startsWith(u8, tok, "--")) {
            const body = tok[2..];
            const eq = std.mem.indexOfScalar(u8, body, '=');
            const name = if (eq) |e| body[0..e] else body;
            var value: ?[]const u8 = if (eq) |e| body[e + 1 ..] else null;
            const idx = indexLong(name) orelse return .{ .err = try std.fmt.allocPrint(
                allocator, "unknown flag --{s}", .{name},
            ) };
            if (flags[idx].takes_value and value == null) {
                if (i + 1 >= argv.len) return .{ .err = try std.fmt.allocPrint(
                    allocator, "flag --{s} needs a value", .{name},
                ) };
                i += 1;
                value = argv[i];
            }
            put(&parsed, idx, value);
            parsed.explicit[idx] = true;
            continue;
        }
        var k: usize = 1;
        while (k < tok.len) : (k += 1) {
            const c = tok[k];
            const idx = indexShort(c) orelse return .{ .err = try std.fmt.allocPrint(
                allocator, "unknown flag -{c}", .{c},
            ) };
            if (flags[idx].takes_value) {
                const rest = tok[k + 1 ..];
                const value = if (rest.len > 0)
                    (if (rest[0] == '=') rest[1..] else rest)
                else blk: {
                    if (i + 1 >= argv.len) return .{ .err = try std.fmt.allocPrint(
                        allocator, "flag -{c} needs a value", .{c},
                    ) };
                    i += 1;
                    break :blk argv[i];
                };
                put(&parsed, idx, value);
                parsed.explicit[idx] = true;
                break;
            }
            put(&parsed, idx, null);
            parsed.explicit[idx] = true;
        }
    }
    applyEnv(&parsed, env);
    return .{ .ok = parsed };
}

pub fn helpText(allocator: std.mem.Allocator) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    const add = struct {
        fn f(a: std.mem.Allocator, list: *std.ArrayList(u8), comptime fmt: []const u8, args: anytype) !void {
            try list.appendSlice(a, try std.fmt.allocPrint(a, fmt, args));
        }
    }.f;

    try out.appendSlice(allocator,
        "cuda-probe \xe2\x80\x94 fast CUDA / MPS health probe\n\n" ++
        "USAGE\n  cuda-probe [flags]\n\nFLAGS\n");

    comptime var max_left: usize = 0;
    inline for (flags) |f| {
        const l = (if (f.short != null) @as(usize, 9) else 8) + f.long.len +
            (if (f.takes_value) @as(usize, 6) else 0);
        max_left = @max(max_left, l);
    }
    inline for (flags) |f| {
        var left: std.ArrayList(u8) = .empty;
        if (f.short) |c| {
            try add(allocator, &left, "  -{c}, --{s}", .{ c, f.long });
        } else {
            try add(allocator, &left, "      --{s}", .{f.long});
        }
        if (f.takes_value) try left.appendSlice(allocator, " VALUE");
        try out.appendSlice(allocator, left.items);
        var pad = max_left -| left.items.len + 2;
        while (pad > 0) : (pad -= 1) try out.append(allocator, ' ');
        try out.appendSlice(allocator, f.summary);
        if (f.env) |key| {
            try add(allocator, &out, " [env {s}]", .{key});
        }
        try out.append(allocator, '\n');
    }
    try out.appendSlice(allocator,
        "\nEXIT\n  0 pass, 1 preflight, 2 cuInit, 3 enumerate, 4 context,\n" ++
        "  5 kernel, 6 stress, 7 no CUDA device\n\n" ++
        "EXAMPLES\n" ++
        "  cuda-probe --json\n" ++
        "  cuda-probe --dry-run --expect-uid 1000\n" ++
        "  cuda-probe --service --interval 15 --port 9111\n");
    return out.items;
}

fn testEnv(key: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, key, "CUDA_PROBE_STRESS")) return "9";
    if (std.mem.eql(u8, key, "CUDA_PROBE_PORT")) return "9111";
    return null;
}

fn parseArgs(allocator: std.mem.Allocator, argv: []const []const u8) !Parsed {
    return switch (try parse(allocator, argv, testEnv)) {
        .ok => |p| p,
        .err => return error.TestExpectedOk,
    };
}

test "long, short and inline-value flags" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const p = try parseArgs(a, &.{ "--json", "-s2", "--device=3", "--service" });
    try std.testing.expect(p.isSet("json"));
    try std.testing.expect(p.isSet("service"));
    try std.testing.expectEqual(@as(i64, 2), p.getInt("stress", 0));
    try std.testing.expectEqual(@as(i64, 3), p.getInt("device", 0));
}

test "environment fallbacks and defaults" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const p = try parseArgs(arena.allocator(), &.{});
    try std.testing.expectEqual(@as(i64, 9), p.getInt("stress", 0)); // env wins
    try std.testing.expectEqual(@as(i64, 60), p.getInt("interval", 0)); // default
    try std.testing.expectEqual(@as(i64, 9111), p.getInt("port", 0)); // env
    try std.testing.expect(!p.isSet("json"));
}

test "unknown flag returns diagnostic" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const r = try parse(arena.allocator(), &.{"--jso"}, testEnv);
    switch (r) {
        .ok => return error.TestExpectedError,
        .err => |e| try std.testing.expect(std.mem.indexOf(u8, e, "jso") != null),
    }
}

test "help text lists every flag" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const text = try helpText(arena.allocator());
    inline for (flags) |f| {
        try std.testing.expect(std.mem.indexOf(u8, text, f.long) != null);
    }
}
