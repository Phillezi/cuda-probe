//! In-process fuzz test for the comptime CLI parser. Arbitrary bytes are
//! split into tokens and fed to parse(); it must never crash or hang.
const std = @import("std");
const cli = @import("cli.zig");

const corpus = [_][]const u8{
    "--json", "--dry-run", "--service", "--device=3", "--device", "2",
    "-s8", "-w2", "-j", "--jso", "-x", "--", "--expect-uid=1000",
    "--interval=15", "--port", "9111", "--listen", "127.0.0.1",
};

fn noEnv(_: []const u8) ?[]const u8 {
    return null;
}

test "fuzz: cli.parse" {
    try std.testing.fuzz({}, struct {
        fn one(_: void, smith: *std.testing.Smith) !void {
            var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
            defer arena.deinit();
            const a = arena.allocator();

            var buf: [2048]u8 = undefined;
            const src = if (smith.eos()) blk: {
                const idx = smith.valueRangeLessThan(u32, 0, @intCast(corpus.len));
                break :blk corpus[idx];
            } else blk: {
                const n = smith.slice(&buf);
                break :blk buf[0..n];
            };

            var argv: std.ArrayList([]const u8) = .empty;
            var tokens = std.mem.tokenizeScalar(u8, src, ' ');
            while (tokens.next()) |tok| {
                try argv.append(a, tok);
                if (argv.items.len > 256) break;
            }
            _ = cli.parse(a, argv.items, noEnv) catch {};
        }
    }.one, .{ .corpus = &corpus });
}
