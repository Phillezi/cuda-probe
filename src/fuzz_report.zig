//! Fuzz JSON rendering: arbitrary bytes placed in report strings must still
//! produce syntactically valid JSON (std.json.Stringify does the escaping).
const std = @import("std");
const report_mod = @import("report.zig");

const corpus = [_][]const u8{
    "plain", "quote\"", "newline\n", "tab\t", "backslash\\", "\x00\x01\x1f",
    "\"\\/\x08\x0c\r", "unicode: \xc3\xa6",
};

test "fuzz: JSON escaping stays valid" {
    try std.testing.fuzz({}, struct {
        fn one(_: void, smith: *std.testing.Smith) !void {
            var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
            defer arena.deinit();
            const a = arena.allocator();

            var buf: [1024]u8 = undefined;
            const src = if (smith.eos()) blk: {
                const idx = smith.valueRangeLessThan(u32, 0, @intCast(corpus.len));
                break :blk corpus[idx];
            } else blk: {
                const n = smith.slice(&buf);
                break :blk buf[0..n];
            };

            var r = report_mod.Report.init(a);
            r.mps.verdict = a.dupe(u8, src) catch return;
            const json = report_mod.toJson(&r) catch return;
            const parsed = std.json.parseFromSlice(std.json.Value, a, json, .{}) catch
                return error.InvalidJson;
            parsed.deinit();
        }
    }.one, .{ .corpus = &corpus });
}
