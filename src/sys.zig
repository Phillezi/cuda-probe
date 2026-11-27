//! Thin syscall compat layer, in the spirit of zash/sys.zig.
//!
//! Linux raw syscalls are used for file metadata, processes and sockets;
//! libc is linked only for getenv/dlopen/dlsym and directory iteration.
//! Keeping this in one place means the probe modules stay allocation-light
//! and easy to reason about.

const std = @import("std");
const linux = std.os.linux;
const E = linux.E;

pub const Fd = i32;
pub const Pid = i32;

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
extern "c" fn opendir(name: [*:0]const u8) ?*anyopaque;
extern "c" fn readdir(dir: *anyopaque) ?*Dirent;
extern "c" fn closedir(dir: *anyopaque) c_int;

const Dirent = extern struct {
    d_ino: u64,
    d_off: i64,
    d_reclen: u16,
    d_type: u8,
    d_name: [256]u8,
};

/// Process environment lookup; empty values are treated as unset.
pub fn env(key: []const u8) ?[]const u8 {
    var buf: [256]u8 = undefined;
    const z = pathZ(key, &buf) orelse return null;
    const v = getenv(z) orelse return null;
    const s = std.mem.span(v);
    return if (s.len == 0) null else s;
}

pub fn pathZ(path: []const u8, buf: []u8) ?[*:0]const u8 {
    if (path.len >= buf.len) return null;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    return @ptrCast(buf[0 .. path.len + 1].ptr);
}

pub fn uid() u32 {
    return @intCast(linux.getuid());
}
pub fn euid() u32 {
    return @intCast(linux.geteuid());
}
pub fn gid() u32 {
    return @intCast(linux.getgid());
}
pub fn pid() Pid {
    return @intCast(linux.getpid());
}

pub fn nowNs() i128 {
    var ts: linux.timespec = undefined;
    if (linux.errno(linux.clock_gettime(linux.CLOCK.MONOTONIC, &ts)) != .SUCCESS)
        return 0;
    return @as(i128, ts.sec) * std.time.ns_per_s + ts.nsec;
}
pub fn nowMs() i64 {
    return @intCast(@divTrunc(nowNs(), std.time.ns_per_ms));
}
/// Wall-clock (UTC) milliseconds, used for HTTP dates and Last-Modified.
pub fn unixNowMs() u64 {
    var ts: linux.timespec = undefined;
    if (linux.errno(linux.clock_gettime(linux.CLOCK.REALTIME, &ts)) != .SUCCESS)
        return 0;
    return @as(u64, @intCast(ts.sec)) * 1000 + @as(u64, @intCast(@divTrunc(ts.nsec, std.time.ns_per_ms)));
}
pub fn sleepMs(ms: u64) void {
    var req = linux.timespec{
        .sec = @intCast(ms / 1000),
        .nsec = @intCast((ms % 1000) * std.time.ns_per_ms),
    };
    var rem: linux.timespec = undefined;
    while (true) {
        if (linux.errno(linux.nanosleep(&req, &rem)) == .SUCCESS) break;
        req = rem; // interrupted by a signal: finish the remaining time
    }
}

pub const FileInfo = struct {
    exists: bool = false,
    accessible: bool = false,
    uid: u32 = 0,
    gid: u32 = 0,
    mode: u16 = 0,
};

/// statx with only UID/GID/MODE requested. Returns .exists=false on ENOENT.
pub fn fileInfo(path: []const u8) FileInfo {
    var out = FileInfo{};
    var buf: [4096]u8 = undefined;
    const z = pathZ(path, &buf) orelse return out;
    var stx: linux.Statx = undefined;
    const rc = linux.statx(linux.AT.FDCWD, z, 0, .{
        .TYPE = true, .UID = true, .GID = true, .MODE = true,
    }, &stx);
    switch (linux.errno(rc)) {
        .SUCCESS => {},
        else => return out,
    }
    out.exists = true;
    out.uid = stx.uid;
    out.gid = stx.gid;
    // Keep S_IFMT bits: callers use isSocket()/isFifo(), and mask with 07777
    // themselves when printing permissions.
    out.mode = stx.mode;
    out.accessible = linux.errno(linux.access(z, 0o6)) == .SUCCESS; // R_OK|W_OK
    return out;
}

/// True when path is writable by this process (W_OK).
pub fn writable(path: []const u8) bool {
    var buf: [4096]u8 = undefined;
    const z = pathZ(path, &buf) orelse return false;
    return linux.errno(linux.access(z, 0o2)) == .SUCCESS; // W_OK
}

pub fn isSocket(mode: u16) bool {
    return (mode & 0o170000) == 0o140000;
}
pub fn isFifo(mode: u16) bool {
    return (mode & 0o170000) == 0o010000;
}

pub const DirIter = struct {
    dir: ?*anyopaque,

    pub fn open(path: []const u8) ?DirIter {
        var buf: [4096]u8 = undefined;
        const z = pathZ(path, &buf) orelse return null;
        const d = opendir(z) orelse return null;
        return .{ .dir = d };
    }
    pub fn close(self: *DirIter) void {
        if (self.dir) |d| _ = closedir(d);
        self.dir = null;
    }
    /// Returns a copy of the next entry name.
    pub fn next(self: *DirIter, allocator: std.mem.Allocator) ?[]u8 {
        const d = self.dir orelse return null;
        const ent = readdir(d) orelse return null;
        const name = std.mem.sliceTo(&ent.d_name, 0);
        return allocator.dupe(u8, name) catch null;
    }
};

pub fn readFile(allocator: std.mem.Allocator, path: []const u8) ?[]u8 {
    var pbuf: [4096]u8 = undefined;
    const z = pathZ(path, &pbuf) orelse return null;
    const fd = linux.openat(linux.AT.FDCWD, z, .{ .ACCMODE = .RDONLY }, 0);
    if (linux.errno(fd) != .SUCCESS) return null;
    defer _ = linux.close(@intCast(fd));

    var out: std.ArrayList(u8) = .empty;
    var chunk: [4096]u8 = undefined;
    while (true) {
        const n = linux.read(@intCast(fd), &chunk, chunk.len);
        switch (linux.errno(n)) {
            .SUCCESS => {
                if (n == 0) break;
                out.appendSlice(allocator, chunk[0..n]) catch return null;
                if (out.items.len > 4 * 1024 * 1024) break;
            },
            .INTR => continue,
            else => return null,
        }
    }
    // toOwnedSlice shrinks capacity so callers can free with the exact length.
    return out.toOwnedSlice(allocator) catch null;
}

pub fn resolveUser(allocator: std.mem.Allocator, id: u32) ![]const u8 {
    const text = readFile(allocator, "/etc/passwd") orelse
        return std.fmt.allocPrint(allocator, "{d}", .{id});
    defer allocator.free(text);
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        var fields = std.mem.splitScalar(u8, line, ':');
        const name = fields.next() orelse continue;
        _ = fields.next() orelse continue;
        _ = fields.next() orelse continue;
        const uid_s = fields.next() orelse continue;
        const parsed = std.fmt.parseInt(u32, uid_s, 10) catch continue;
        if (parsed == id) return allocator.dupe(u8, name);
    }
    return std.fmt.allocPrint(allocator, "{d}", .{id});
}

pub fn fork() ?Pid {
    const rc = linux.fork();
    return if (linux.errno(rc) == .SUCCESS) @intCast(rc) else null;
}

pub fn errnoCode(rc: c_int) u16 {
    return @intFromEnum(linux.errno(@as(usize, @intCast(@as(u32, @bitCast(rc))))));
}

pub fn pipe() ?[2]Fd {
    var fds: [2]Fd = undefined;
    const rc = linux.pipe(&fds);
    return if (linux.errno(rc) == .SUCCESS) fds else null;
}

pub fn setNonBlocking(fd: Fd) void {
    const flags = linux.fcntl(fd, linux.F.GETFL, 0);
    if (linux.errno(flags) != .SUCCESS) return;
    const nonblock: u32 = @bitCast(linux.O{ .NONBLOCK = true });
    const rc = linux.fcntl(fd, linux.F.SETFL,
        (@as(u32, @intCast(flags)) | nonblock));
    _ = linux.errno(rc);
}

/// Returns null while the child is still running, otherwise its exit code.
pub fn waitpidNoHang(child_pid: Pid) ?u8 {
    var status: i32 = 0;
    const WNOHANG: u32 = 1;
    const rc = linux.waitpid(child_pid, &status, WNOHANG);
    switch (linux.errno(rc)) {
        .SUCCESS => {
            if (rc == 0) return null;
            if ((status & 0x7f) == 0) return @intCast((status >> 8) & 0xff);
            return @intCast(128 + (status & 0x7f));
        },
        else => return 1,
    }
}

pub fn killPid(child_pid: Pid) void {
    _ = linux.kill(child_pid, linux.SIG.KILL);
}

pub fn waitpid(child_pid: Pid) u8 {
    var status: i32 = 0;
    while (true) {
        const rc = linux.waitpid(child_pid, &status, 0);
        switch (linux.errno(rc)) {
            .SUCCESS => break,
            .INTR => continue,
            else => return 1,
        }
    }
    if ((status & 0x7f) == 0) return @intCast((status >> 8) & 0xff);
    return 1;
}

pub fn exit(code: u8) noreturn {
    linux.exit_group(code);
}

// ── Minimal HTTP transport ──────────────────────────────────────────

pub const SocketError = error{SocketFailed};

pub fn tcpListen(host: []const u8, port: u16, reuse_port: bool) !Fd {
    const fd = linux.socket(linux.AF.INET, linux.SOCK.STREAM, 0);
    if (linux.errno(fd) != .SUCCESS) return error.SocketFailed;
    const f: Fd = @intCast(fd);
    errdefer _ = linux.close(f);

    var one: i32 = 1;
    _ = linux.setsockopt(f, linux.SOL.SOCKET, linux.SO.REUSEADDR,
        std.mem.asBytes(&one).ptr, @sizeOf(@TypeOf(one)));
    if (reuse_port) {
        _ = linux.setsockopt(f, linux.SOL.SOCKET, linux.SO.REUSEPORT,
            std.mem.asBytes(&one).ptr, @sizeOf(@TypeOf(one)));
    }

    const addr = linux.sockaddr.in{
        .family = linux.AF.INET,
        .port = std.mem.nativeToBig(u16, port),
        .addr = if (std.mem.eql(u8, host, "0.0.0.0") or host.len == 0)
            0
        else
            std.mem.nativeToBig(u32, parseIpv4(host) orelse 0),
    };
    const rc = linux.bind(f, @ptrCast(&addr), @sizeOf(@TypeOf(addr)));
    if (linux.errno(rc) != .SUCCESS) return error.SocketFailed;
    if (linux.errno(linux.listen(f, 64)) != .SUCCESS) return error.SocketFailed;
    return f;
}

fn parseIpv4(s: []const u8) ?u32 {
    var parts: [4]u8 = undefined;
    var it = std.mem.splitScalar(u8, s, '.');
    var i: usize = 0;
    while (it.next()) |part| {
        if (i >= 4) return null;
        parts[i] = std.fmt.parseInt(u8, part, 10) catch return null;
        i += 1;
    }
    if (i != 4) return null;
    return (@as(u32, parts[0]) << 24) | (@as(u32, parts[1]) << 16) |
        (@as(u32, parts[2]) << 8) | parts[3];
}

/// TCP_NODELAY avoids delayed-ACK stalls on persistent HTTP connections.
pub fn setTcpNoDelay(fd: Fd) void {
    const one: i32 = 1;
    _ = linux.setsockopt(fd, linux.IPPROTO.TCP, linux.TCP.NODELAY,
        std.mem.asBytes(&one).ptr, @sizeOf(@TypeOf(one)));
}

pub fn accept(listener: Fd) ?Fd {
    const rc = linux.accept4(listener, null, null, 0);
    return if (linux.errno(rc) == .SUCCESS) @intCast(rc) else null;
}

pub fn readFd(fd: Fd, buf: []u8) ?usize {
    const n = linux.read(fd, buf.ptr, buf.len);
    return if (linux.errno(n) == .SUCCESS) n else null;
}

pub fn writeAll(fd: Fd, bytes: []const u8) bool {
    var off: usize = 0;
    while (off < bytes.len) {
        const n = linux.write(fd, bytes[off..].ptr, bytes.len - off);
        switch (linux.errno(n)) {
            .SUCCESS => {
                if (n == 0) return false;
                off += n;
            },
            .INTR => continue,
            else => return false,
        }
    }
    return true;
}

pub fn close(fd: Fd) void {
    _ = linux.close(fd);
}

/// True when fd is a terminal. Mirrors zash/sys.zig (TCGETS ioctl).
pub fn isatty(fd: Fd) bool {
    var termios: linux.termios = undefined;
    return linux.errno(linux.ioctl(fd, 0x5401, @intFromPtr(&termios))) == .SUCCESS;
}

/// Colors only for interactive terminals, respecting NO_COLOR and TERM=dumb.
pub fn useColor(fd: Fd) bool {
    if (!isatty(fd)) return false;
    if (env("NO_COLOR") != null) return false;
    if (env("TERM")) |term| {
        if (std.ascii.eqlIgnoreCase(term, "dumb")) return false;
    }
    return true;
}

test "pathZ produces a terminated path" {
    var buf: [32]u8 = undefined;
    const z = pathZ("/dev/null", &buf).?;
    try std.testing.expectEqualStrings("/dev/null", std.mem.span(z));
}

test "parseIpv4" {
    try std.testing.expectEqual(@as(u32, 0x7f000001), parseIpv4("127.0.0.1").?);
    try std.testing.expectEqual(@as(u32, 0x0a000001), parseIpv4("10.0.0.1").?);
    try std.testing.expect(parseIpv4("not-an-ip") == null);
}

test "fileInfo reports existing files" {
    const f = fileInfo("/dev/null");
    try std.testing.expect(f.exists);
    const missing = fileInfo("/definitely/not/here");
    try std.testing.expect(!missing.exists);
}

test "resolveUser falls back to numeric uid" {
    const name = try resolveUser(std.testing.allocator, 4294967294);
    defer std.testing.allocator.free(name);
    try std.testing.expect(name.len > 0);
}
