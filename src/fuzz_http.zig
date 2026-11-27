//! Fuzz the HTTP request-line parser and the allocation-free cache reader.
//! Input bytes must never cause an out-of-bounds slice or a panic.
const std = @import("std");
const service = @import("service.zig");

const corpus = [_][]const u8{
    "GET /json HTTP/1.1\r\n",
    "GET /healthz HTTP/1.1\r\n",
    "GET /stats?x=1 HTTP/1.1\r\n",
    "POST /json HTTP/1.1\r\n",
    "GET\r\n",
    "",
};

const Context = struct {
    cache: *service.Cache,
    buf: [service.MAX_REPORT]u8 = undefined,
    small: [32]u8 = undefined,
};

test "fuzz: parseRequest and cache.read" {
    var cache = try service.Cache.init(std.testing.allocator);
    defer cache.deinit();
    cache.update("{\"ok\":true}", "PASS\n", "cuda_probe_status 1\n", 0);
    var ctx = Context{ .cache = &cache };

    try std.testing.fuzz(&ctx, struct {
        fn one(c: *Context, smith: *std.testing.Smith) !void {
            var linebuf: [4096]u8 = undefined;
            const line = if (smith.eos()) blk: {
                const idx = smith.valueRangeLessThan(u32, 0, @intCast(corpus.len));
                break :blk corpus[idx];
            } else blk: {
                const n = smith.slice(&linebuf);
                break :blk linebuf[0..n];
            };
            const r = service.parseRequest(line);
            // Slices must never be longer than the input; the only allowed
            // synthetic value is the default "/" target.
            if (r.method.len > line.len) return error.BadMethod;
            if (r.target.len > line.len and !std.mem.eql(u8, r.target, "/"))
                return error.BadTarget;
            if (std.mem.indexOfScalar(u8, r.target, '?') != null)
                return error.UnstrippedQuery;

            // HTTP-date parser must tolerate arbitrary bytes.
            _ = service.parseHttpDate(line);
            _ = service.headerValue(line, "if-modified-since");

            if (std.mem.eql(u8, r.target, "/text")) {
                _ = c.cache.read(.human, &c.buf);
            } else if (std.mem.eql(u8, r.target, "/healthz")) {
                _ = c.cache.exit_code.load(.acquire);
            } else {
                _ = c.cache.read(.json, &c.small); // exercise truncation path
            }
        }
    }.one, .{ .corpus = &corpus });
}
