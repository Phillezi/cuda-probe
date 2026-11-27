//! cuda-probe entry point. One-shot by default, polling service with
//! --service. Flags come from the comptime table in cli.zig.

const std = @import("std");
const cli = @import("cli.zig");
const probe = @import("probe.zig");
const report_mod = @import("report.zig");
const service = @import("service.zig");
const sys = @import("sys.zig");

const version = "cuda-probe 0.2.0";
extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

fn writeFd(fd: i32, s: []const u8) void {
    _ = sys.writeAll(fd, s);
}

pub fn main(init: std.process.Init) !void {
    // c_allocator has no leak checker; the short-lived allocations in help
    // and argument parsing are intentionally not freed before exit.
    const allocator = std.heap.c_allocator;

    const all_args = try init.minimal.args.toSlice(allocator);
    const argv: []const []const u8 = if (all_args.len > 0) all_args[1..] else &.{};

    const result = try cli.parse(allocator, argv, sys.env);
    const args = switch (result) {
        .err => |msg| {
            writeFd(2, "cuda-probe: ");
            writeFd(2, msg);
            writeFd(2, "\n");
            std.process.exit(1);
        },
        .ok => |p| p,
    };

    if (args.isSet("help")) {
        writeFd(1, try cli.helpText(allocator));
        return;
    }
    if (args.isSet("version")) {
        writeFd(1, version ++ "\n");
        return;
    }

    var opts = probe.Options{
        .device = args.getInt("device", 0),
        .stress = args.getInt("stress", 4),
        .wait = args.getInt("wait", 0),
        .dry = args.isSet("dry-run"),
    };
    if (args.isSet("expect-uid")) {
        opts.expect_uid = std.fmt.parseInt(u32, args.get("expect-uid"), 10) catch {
            writeFd(2, "cuda-probe: --expect-uid needs a numeric uid\n");
            std.process.exit(1);
        };
    }

    if (args.isSet("no-mps")) {
        // The driver reads this at cuInit(); pointing it at a directory that
        // does not exist bypasses MPS and isolates it as the cause of a hang.
        _ = setenv("CUDA_MPS_PIPE_DIRECTORY", "/tmp/cuda-probe-mps-disabled", 1);
    }

    if (args.isSet("stress-child")) {
        const fd = std.fmt.parseInt(i32, args.get("child-fd"), 10) catch 1;
        std.process.exit(probe.childMain(fd, opts));
    }

    const json = args.isSet("json");
    probe.progress_fd = if (json) 2 else 1;
    probe.timeout_s = @intCast(@max(0, args.getInt("timeout", 0)));

    if (args.isSet("service")) {
        const port = std.fmt.parseInt(u16, args.get("port"), 10) catch 9111;
        // Keep the periodic poll light by default: no forked stress clients
        // unless the user explicitly enabled them.
        if (!args.isExplicit("stress")) opts.stress = 0;
        const cfg = service.Config{
            .interval_s = @intCast(@max(0, args.getInt("interval", 60))),
            .host = args.get("listen"),
            .port = port,
            .workers = @intCast(@max(1, args.getInt("workers", 1))),
            .opts = opts,
        };
        try service.run(allocator, cfg);
        return;
    }

    const watchdog = probe.beginWatchdog();

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const report = try probe.run(a, opts);
    probe.endWatchdog(watchdog);
    const text = if (json) try report_mod.toJson(&report) else try report_mod.toHuman(&report, sys.useColor(1));
    writeFd(1, text);
    std.process.exit(report.exit_code);
}

test "cli flag table is consistent" {
    inline for (cli.flags) |f| {
        try std.testing.expect(f.long.len > 0);
        try std.testing.expect(f.summary.len > 0);
    }
    try std.testing.expectEqual(@as(usize, 17), cli.flags.len);
}
