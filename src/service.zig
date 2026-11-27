//! Service mode: poll in a background thread, cache the latest report, and
//! serve it over HTTP as JSON.
//!
//! The HTTP hot path is allocation-free: the cache owns two fixed-size
//! buffers and publishes the active one with a seqlock, responses are built
//! with bufPrint on the stack, and request parsing only slices a stack
//! buffer. Allocations happen only in the poller (every N seconds).

const std = @import("std");
const sys = @import("sys.zig");
const probe = @import("probe.zig");
const report_mod = @import("report.zig");

const INDEX_HTML = @embedFile("index.html");
pub const MAX_REPORT = 128 * 1024;
const REQ_BUFFER = 8192;
pub const BodyKind = enum { json, human, metrics };

pub const Config = struct {
    interval_s: u64 = 30,
    host: []const u8 = "127.0.0.1",
    port: u16 = 9111,
    workers: usize = 8,
    opts: probe.Options = .{},
};

const Slot = struct {
    json: []u8,
    human: []u8,
    metrics: []u8,
    json_len: usize = 0,
    human_len: usize = 0,
    metrics_len: usize = 0,
};

pub const Cache = struct {
    allocator: std.mem.Allocator,
    slots: [2]Slot,
    active: std.atomic.Value(usize) = .init(0),
    /// Even = stable, odd = writer in progress. Readers retry on mismatch.
    version: std.atomic.Value(usize) = .init(0),
    ready: std.atomic.Value(bool) = .init(false),
    exit_code: std.atomic.Value(u8) = .init(1),
    polls: std.atomic.Value(u64) = .init(0),
    failures: std.atomic.Value(u64) = .init(0),
    last_success_ms: std.atomic.Value(u64) = .init(0),
    updated_ms: std.atomic.Value(u64) = .init(0),
    started_ms: u64,

    pub fn init(allocator: std.mem.Allocator) !Cache {
        var slots: [2]Slot = undefined;
        for (&slots) |*s| {
            s.json = try allocator.alloc(u8, MAX_REPORT);
            s.human = try allocator.alloc(u8, MAX_REPORT);
            s.metrics = try allocator.alloc(u8, MAX_REPORT);
        }
        return .{
            .allocator = allocator,
            .slots = slots,
            .started_ms = @intCast(@divTrunc(sys.nowNs(), std.time.ns_per_ms)),
        };
    }

    pub fn deinit(self: *Cache) void {
        for (&self.slots) |*s| {
            self.allocator.free(s.json);
            self.allocator.free(s.human);
            self.allocator.free(s.metrics);
        }
    }

    fn publish(dst: []u8, len: *usize, src: []const u8) void {
        const n = @min(src.len, dst.len);
        @memcpy(dst[0..n], src[0..n]);
        len.* = n;
    }

    pub fn update(self: *Cache, json: []const u8, human: []const u8, metrics: []const u8, code: u8) void {
        // Writer enters the critical section.
        _ = self.version.fetchAdd(1, .acq_rel);
        const next = 1 - self.active.load(.acquire);
        publish(self.slots[next].json, &self.slots[next].json_len, json);
        publish(self.slots[next].human, &self.slots[next].human_len, human);
        publish(self.slots[next].metrics, &self.slots[next].metrics_len, metrics);
        self.active.store(next, .release);

        const now: u64 = @intCast(@divTrunc(sys.nowNs(), std.time.ns_per_ms));
        self.updated_ms.store(sys.unixNowMs(), .release);
        self.exit_code.store(code, .release);
        _ = self.polls.fetchAdd(1, .acq_rel);
        if (code == 0) {
            self.last_success_ms.store(now, .release);
            self.failures.store(0, .release);
        } else {
            _ = self.failures.fetchAdd(1, .acq_rel);
        }
        // Writer leaves the critical section.
        _ = self.version.fetchAdd(1, .release);
        self.ready.store(true, .release);
    }

    /// Seqlock read into a caller-owned buffer. No allocation, no lock.
    pub fn read(self: *Cache, which: BodyKind, out: []u8) ?[]const u8 {
        if (!self.ready.load(.acquire)) return null;
        while (true) {
            const v1 = self.version.load(.acquire);
            if ((v1 & 1) != 0) {
                std.atomic.spinLoopHint();
                continue;
            }
            const slot = &self.slots[self.active.load(.acquire)];
            const src = switch (which) { .json => slot.json, .human => slot.human, .metrics => slot.metrics };
            const src_len = switch (which) {
                .json => slot.json_len, .human => slot.human_len, .metrics => slot.metrics_len,
            };
            const n = @min(src_len, out.len);
            @memcpy(out[0..n], src[0..n]);
            if (self.version.load(.acquire) == v1) return out[0..n];
        }
    }

    pub const Stats = struct {
        polls: u64,
        exit_code: u8,
        consecutive_failures: u64,
        last_success_ms: u64,
        uptime_s: f64,
    };

    pub fn stats(self: *Cache) Stats {
        const now: u64 = @intCast(@divTrunc(sys.nowNs(), std.time.ns_per_ms));
        return .{
            .polls = self.polls.load(.acquire),
            .exit_code = self.exit_code.load(.acquire),
            .consecutive_failures = self.failures.load(.acquire),
            .last_success_ms = self.last_success_ms.load(.acquire),
            .uptime_s = @as(f64, @floatFromInt(now -| self.started_ms)) / 1000.0,
        };
    }
};

fn pollLoop(cache: *Cache, allocator: std.mem.Allocator, cfg: Config) void {
    probe.progress_on = false;
    while (true) {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var report = probe.run(a, cfg.opts) catch {
            if (cfg.interval_s == 0) break;
            sleepInterval(cfg.interval_s);
            continue;
        };
        attachServiceStats(&report, cache);
        const json = report_mod.toJson(&report) catch "";
        const human = report_mod.toHuman(&report, false) catch "";
        const metrics = report_mod.toPrometheus(&report) catch "";
        cache.update(json, human, metrics, report.exit_code);
        if (cfg.interval_s == 0) break;
        sleepInterval(cfg.interval_s);
    }
}

fn sleepInterval(seconds: u64) void {
    // 250ms slices keep shutdown reasonably prompt.
    for (0..seconds * 4) |_| sys.sleepMs(250);
}

const Request = struct { method: []const u8, target: []const u8 };

/// Pure request-line parser, kept separate so it can be fuzzed directly.
pub fn parseRequest(line: []const u8) Request {
    const trimmed = std.mem.trim(u8, line, " \t\r\n");
    var parts = std.mem.tokenizeScalar(u8, trimmed, ' ');
    const method = parts.next() orelse "";
    const raw_target = parts.next() orelse "/";
    const target = if (std.mem.indexOfScalar(u8, raw_target, '?')) |q|
        raw_target[0..q]
    else
        raw_target;
    return .{ .method = method, .target = target };
}

const weekdays = [_][]const u8{ "Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat" };
const months = [_][]const u8{ "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec" };

/// RFC 1123 / HTTP-date from Unix seconds, e.g. "Wed, 21 Oct 2015 07:28:00 GMT".
pub fn httpDate(buf: []u8, unix_s: u64) []const u8 {
    const es = std.time.epoch.EpochSeconds{ .secs = unix_s };
    const ds = es.getDaySeconds();
    const yd = es.getEpochDay().calculateYearDay();
    const md = yd.calculateMonthDay();
    return std.fmt.bufPrint(buf, "{s}, {d:0>2} {s} {d:0>4} {d:0>2}:{d:0>2}:{d:0>2} GMT", .{
        weekdays[@intCast((es.getEpochDay().day + 4) % 7)],
        md.day_index + 1,
        months[@as(usize, md.month.numeric()) - 1],
        yd.year,
        ds.getHoursIntoDay(),
        ds.getMinutesIntoHour(),
        ds.getSecondsIntoMinute(),
    }) catch "";
}

/// Parse an HTTP-date back to Unix seconds for If-Modified-Since comparisons.
pub fn parseHttpDate(text: []const u8) ?u64 {
    var fields = std.mem.tokenizeScalar(u8, std.mem.trim(u8, text, " \t\r\n"), ' ');
    _ = fields.next() orelse return null; // weekday (with trailing comma)
    const day = std.fmt.parseInt(u16, fields.next() orelse return null, 10) catch return null;
    const mon_s = fields.next() orelse return null;
    const year = std.fmt.parseInt(u16, fields.next() orelse return null, 10) catch return null;
    const time_s = fields.next() orelse return null;
    const zone = fields.next() orelse return null;
    if (!std.mem.eql(u8, zone, "GMT")) return null;
    if (year < 1970 or day == 0) return null;

    var month: u4 = 1;
    while (month <= 12) : (month += 1) {
        if (std.mem.eql(u8, mon_s, months[month - 1])) break;
    }
    if (month > 12) return null;

    var clock = std.mem.splitScalar(u8, time_s, ':');
    const hour = std.fmt.parseInt(u64, clock.next() orelse return null, 10) catch return null;
    const minute = std.fmt.parseInt(u64, clock.next() orelse return null, 10) catch return null;
    const second = std.fmt.parseInt(u64, clock.next() orelse return null, 10) catch return null;
    if (hour > 23 or minute > 59 or second > 59) return null;

    var days: u64 = 0;
    var y: u16 = 1970;
    while (y < year) : (y += 1) days += std.time.epoch.getDaysInYear(y);
    var m: u4 = 1;
    while (m < month) : (m += 1) days += std.time.epoch.getDaysInMonth(year, @enumFromInt(m));
    days += day - 1;
    return days * std.time.epoch.secs_per_day + hour * 3600 + minute * 60 + second;
}

/// Case-insensitive header lookup that slices the already-resident request.
pub fn headerValue(request: []const u8, name: []const u8) ?[]const u8 {
    var lines = std.mem.splitScalar(u8, request, '\n');
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const key = std.mem.trim(u8, line[0..colon], " \t");
        if (std.ascii.eqlIgnoreCase(key, name))
            return std.mem.trim(u8, line[colon + 1 ..], " \t\r");
    }
    return null;
}

fn appendHeader(buf: []u8, pos: *usize, comptime fmt: []const u8, args: anytype) void {
    const written = std.fmt.bufPrint(buf[pos.*..], fmt, args) catch return;
    pos.* += written.len;
}

fn sendResponse(fd: sys.Fd, status: []const u8, content_type: []const u8,
    body: []const u8, last_modified_s: ?u64, cacheable: bool, keep_alive: bool) void
{
    var header: [768]u8 = undefined;
    var pos: usize = 0;
    appendHeader(&header, &pos, "HTTP/1.1 {s}\r\n", .{status});
    if (content_type.len != 0)
        appendHeader(&header, &pos, "Content-Type: {s}\r\n", .{content_type});
    appendHeader(&header, &pos, "Content-Length: {d}\r\n", .{body.len});

    var datebuf: [64]u8 = undefined;
    appendHeader(&header, &pos, "Date: {s}\r\n", .{httpDate(&datebuf, sys.unixNowMs() / 1000)});
    if (last_modified_s) |lm| {
        var lmbuf: [64]u8 = undefined;
        appendHeader(&header, &pos, "Last-Modified: {s}\r\n", .{httpDate(&lmbuf, lm)});
    }
    appendHeader(&header, &pos, "Cache-Control: {s}\r\n", .{
        if (cacheable) "max-age=0, must-revalidate" else "no-store",
    });
    if (keep_alive) {
        appendHeader(&header, &pos, "Connection: keep-alive\r\nKeep-Alive: timeout=5\r\n\r\n", .{});
    } else {
        appendHeader(&header, &pos, "Connection: close\r\n\r\n", .{});
    }
    _ = sys.writeAll(fd, header[0..pos]);
    _ = sys.writeAll(fd, body);
}

fn sendNotModified(fd: sys.Fd, last_modified_s: u64, keep_alive: bool) void {
    var header: [512]u8 = undefined;
    var pos: usize = 0;
    appendHeader(&header, &pos, "HTTP/1.1 304 Not Modified\r\n", .{});
    var lmbuf: [64]u8 = undefined;
    appendHeader(&header, &pos, "Last-Modified: {s}\r\n", .{httpDate(&lmbuf, last_modified_s)});
    appendHeader(&header, &pos, "Cache-Control: max-age=0, must-revalidate\r\n", .{});
    if (keep_alive) {
        appendHeader(&header, &pos, "Connection: keep-alive\r\nKeep-Alive: timeout=5\r\n\r\n", .{});
    } else {
        appendHeader(&header, &pos, "Connection: close\r\n\r\n", .{});
    }
    _ = sys.writeAll(fd, header[0..pos]);
}

fn sendStats(fd: sys.Fd, cache: *Cache, keep_alive: bool) void {
    const s = cache.stats();
    var body: [512]u8 = undefined;
    const b = std.fmt.bufPrint(&body,
        "{{\n  \"polls\": {d},\n  \"exit_code\": {d},\n" ++
        "  \"consecutive_failures\": {d},\n  \"last_success_ms\": {d},\n" ++
        "  \"uptime_s\": {d:.3}\n}}",
        .{ s.polls, s.exit_code, s.consecutive_failures, s.last_success_ms, s.uptime_s },
    ) catch return;
    sendResponse(fd, "200 OK", "application/json", b, null, false, keep_alive);
}

/// Returns true when the connection may be reused for another request.
fn handleRequest(fd: sys.Fd, cache: *Cache, request: []const u8) bool {
    const line_end = std.mem.indexOfScalar(u8, request, '\n') orelse request.len;
    const line = request[0..line_end];
    const r = parseRequest(line);
    var parts = std.mem.tokenizeScalar(u8, line, ' ');
    _ = parts.next();
    _ = parts.next();
    const version = std.mem.trim(u8, parts.next() orelse "HTTP/1.0", "\r");
    var keep = std.mem.eql(u8, version, "HTTP/1.1");
    if (headerValue(request, "connection")) |v| {
        if (std.ascii.eqlIgnoreCase(v, "close")) keep = false;
    }

    if (!std.mem.eql(u8, r.method, "GET")) {
        sendResponse(fd, "405 Method Not Allowed", "text/plain", "method not allowed\n", null, false, false);
        return false;
    }
    if (std.mem.eql(u8, r.target, "/") or std.mem.eql(u8, r.target, "/index.html")) {
        sendResponse(fd, "200 OK", "text/html; charset=utf-8", INDEX_HTML, null, false, keep);
        return keep;
    }
    if (std.mem.eql(u8, r.target, "/stats")) {
        sendStats(fd, cache, keep);
        return keep;
    }
    if (std.mem.eql(u8, r.target, "/healthz")) {
        // Liveness only: the HTTP service is up. MPS/CUDA failures are
        // health-check data, not a reason to mark this process unhealthy.
        const last = cache.exit_code.load(.acquire);
        var body: [64]u8 = undefined;
        const text = std.fmt.bufPrint(&body, "ok (last probe exit {d})\n", .{last}) catch "ok\n";
        sendResponse(fd, "200 OK", "text/plain", text, null, false, keep);
        return keep;
    }

    var body: [MAX_REPORT]u8 = undefined;
    const which: BodyKind = if (std.mem.eql(u8, r.target, "/text"))
        .human
    else if (std.mem.eql(u8, r.target, "/metrics"))
        .metrics
    else
        .json;
    const content = cache.read(which, &body) orelse {
        sendResponse(fd, "503 Service Unavailable", "text/plain", "no reading yet\n", null, false, keep);
        return keep;
    };

    const last_modified_s = cache.updated_ms.load(.acquire) / 1000;
    if (headerValue(request, "If-Modified-Since")) |ims| {
        if (parseHttpDate(ims)) |since| {
            if (last_modified_s <= since) {
                sendNotModified(fd, last_modified_s, keep);
                return keep;
            }
        }
    }
    const content_type = switch (which) {
        .json => "application/json",
        .human => "text/plain; charset=utf-8",
        .metrics => "text/plain; version=0.0.4; charset=utf-8",
    };
    sendResponse(fd, "200 OK", content_type, content, last_modified_s, true, keep);
    return keep;
}

/// One connection may carry many HTTP/1.1 requests. A 5s idle poll keeps a
/// stalled client from occupying a worker forever.
fn connectionLoop(fd: sys.Fd, cache: *Cache) void {
    defer sys.close(fd);
    var acc: [REQ_BUFFER]u8 = undefined;
    var used: usize = 0;
    while (true) {
        var head_end: ?usize = std.mem.indexOf(u8, acc[0..used], "\r\n\r\n");
        while (head_end == null) {
            if (used == acc.len) {
                sendResponse(fd, "431 Request Header Fields Too Large", "text/plain",
                    "headers too large\n", null, false, false);
                return;
            }
            var pfd = [_]std.posix.pollfd{.{
                .fd = fd, .events = std.os.linux.POLL.IN, .revents = 0,
            }};
            const ready = std.posix.poll(&pfd, 5000) catch 0;
            if (ready == 0) return;
            const n = sys.readFd(fd, acc[used..]) orelse return;
            if (n == 0) return;
            used += n;
            head_end = std.mem.indexOf(u8, acc[0..used], "\r\n\r\n");
        }
        const total = head_end.? + 4;
        const keep = handleRequest(fd, cache, acc[0..head_end.?]);
        used -= total;
        if (used != 0) std.mem.copyForwards(u8, acc[0..used], acc[total .. total + used]);
        if (!keep) return;
    }
}

fn serveLoop(listener: sys.Fd, cache: *Cache) void {
    while (true) {
        const fd = sys.accept(listener) orelse {
            sys.sleepMs(1);
            continue;
        };
        sys.setTcpNoDelay(fd);
        connectionLoop(fd, cache);
    }
}

pub fn run(allocator: std.mem.Allocator, cfg: Config) !void {
    var cache = try Cache.init(allocator);
    defer cache.deinit();

    // SO_REUSEPORT lets the kernel distribute accepted connections across
    // workers, scaling throughput with cores instead of one accept loop.
    const worker_count = @max(@as(usize, 1), cfg.workers);
    const listeners = try allocator.alloc(sys.Fd, worker_count);
    defer allocator.free(listeners);
    for (listeners) |*fd| fd.* = try sys.tcpListen(cfg.host, cfg.port, worker_count > 1);
    defer for (listeners) |fd| sys.close(fd);

    // First reading before accepting requests so "/" is useful immediately.
    pollOnce(&cache, allocator, cfg);
    const poller = try std.Thread.spawn(.{}, pollLoop, .{ &cache, allocator, cfg });
    defer poller.join();

    var workers: std.ArrayList(std.Thread) = .empty;
    defer {
        for (workers.items) |t| t.join();
        workers.deinit(allocator);
    }
    for (listeners[1..]) |fd| {
        try workers.append(allocator, try std.Thread.spawn(.{}, serveLoop, .{ fd, &cache }));
    }

    _ = sys.writeAll(2, "cuda-probe: service listening\n");
    var msg: [256]u8 = undefined;
    if (std.fmt.bufPrint(&msg, "cuda-probe: GET http://{s}:{d}/json ({d} workers)\n",
        .{ cfg.host, cfg.port, worker_count })) |m|
    {
        _ = sys.writeAll(2, m);
    } else |_| {}

    serveLoop(listeners[0], &cache);
}

fn attachServiceStats(report: *report_mod.Report, cache: *Cache) void {
    const s = cache.stats();
    report.service = .{
        .polls = s.polls + 1,
        .exit_code = report.exit_code,
        .consecutive_failures = if (report.exit_code == 0) 0 else s.consecutive_failures + 1,
        .uptime_s = s.uptime_s,
    };
}

fn pollOnce(cache: *Cache, allocator: std.mem.Allocator, cfg: Config) void {
    probe.progress_on = false;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var report = probe.run(a, cfg.opts) catch return;
    attachServiceStats(&report, cache);
    const json = report_mod.toJson(&report) catch return;
    const human = report_mod.toHuman(&report, false) catch return;
    const metrics = report_mod.toPrometheus(&report) catch return;
    cache.update(json, human, metrics, report.exit_code);
}

test "parseRequest handles query strings and missing parts" {
    const a = parseRequest("GET /json?pretty=1 HTTP/1.1\r\n");
    try std.testing.expectEqualStrings("GET", a.method);
    try std.testing.expectEqualStrings("/json", a.target);
    const b = parseRequest("POST");
    try std.testing.expectEqualStrings("POST", b.method);
    try std.testing.expectEqualStrings("/", b.target);
    const c = parseRequest("");
    try std.testing.expectEqualStrings("", c.method);
}

test "cache publishes JSON and human without allocating in readers" {
    var cache = try Cache.init(std.testing.allocator);
    defer cache.deinit();
    var tiny: [16]u8 = undefined;
    try std.testing.expect(cache.read(.json, &tiny) == null);
    cache.update("{\"status\":\"pass\"}", "PASS\n", "cuda_probe_status 1\n", 0);
    var buf: [256]u8 = undefined;
    const j = cache.read(.json, &buf).?;
    try std.testing.expectEqualStrings("{\"status\":\"pass\"}", j);
    const h = cache.read(.human, &buf).?;
    try std.testing.expectEqualStrings("PASS\n", h);
    const s = cache.stats();
    try std.testing.expectEqual(@as(u64, 1), s.polls);
    try std.testing.expectEqual(@as(u8, 0), s.exit_code);
    try std.testing.expectEqual(@as(u64, 0), s.consecutive_failures);
}

test "HTTP-date round trip" {
    var buf: [64]u8 = undefined;
    const date = httpDate(&buf, 1445880500); // Wed, 26 Oct 2015 08:48:20 GMT (verify below)
    try std.testing.expect(std.mem.endsWith(u8, date, " GMT"));
    const parsed = parseHttpDate(date).?;
    try std.testing.expectEqual(@as(u64, 1445880500), parsed);
}

test "If-Modified-Since header lookup is case-insensitive" {
    const req = "GET /json HTTP/1.1\r\nHost: x\r\nIf-Modified-Since: Wed, 21 Oct 2015 07:28:00 GMT\r\n\r\n";
    const v = headerValue(req, "if-modified-since").?;
    try std.testing.expectEqual(@as(u64, 1445412480), parseHttpDate(v).?);
    try std.testing.expect(headerValue(req, "X-Missing") == null);
}

test "cache failure counter resets on success" {
    var cache = try Cache.init(std.testing.allocator);
    defer cache.deinit();
    cache.update("{}", "bad", "cuda_probe_status 0\n", 2);
    cache.update("{}", "bad", "cuda_probe_status 0\n", 2);
    try std.testing.expectEqual(@as(u64, 2), cache.stats().consecutive_failures);
    cache.update("{}", "good", "cuda_probe_status 1\n", 0);
    try std.testing.expectEqual(@as(u64, 0), cache.stats().consecutive_failures);
}
