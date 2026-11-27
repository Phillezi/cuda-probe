//! Optional NVML readings (the numbers `nvidia-smi` shows): temperature,
//! power draw, GPU/memory utilization and VRAM used. NVML is loaded lazily;
//! if it is unavailable (common in minimal containers) the report simply
//! omits these fields instead of failing the probe.

const std = @import("std");

extern "c" fn dlopen(filename: [*:0]const u8, flags: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: *anyopaque, symbol: [*:0]const u8) ?*anyopaque;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;
const OK: c_int = 0;
const NVML_TEMPERATURE_GPU: c_int = 0;

const Device = ?*anyopaque;
const Memory = extern struct { total: u64, free: u64, used: u64 };
const Utilization = extern struct { gpu: c_uint, memory: c_uint };

pub const Readings = struct {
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

fn lookup(comptime T: type, handle: *anyopaque, name: [:0]const u8) ?T {
    const sym = dlsym(handle, name) orelse return null;
    return @ptrCast(@alignCast(sym));
}

const Nvml = struct {
    handle: *anyopaque,
    init: *const fn () callconv(.c) c_int,
    shutdown: *const fn () callconv(.c) c_int,
    getCount: *const fn (*c_uint) callconv(.c) c_int,
    getHandle: *const fn (c_uint, *Device) callconv(.c) c_int,
    getName: *const fn (Device, [*]u8, c_uint) callconv(.c) c_int,
    getTemp: *const fn (Device, c_int, *c_uint) callconv(.c) c_int,
    getPower: *const fn (Device, *c_uint) callconv(.c) c_int,
    getUtil: *const fn (Device, *Utilization) callconv(.c) c_int,
    getMemory: *const fn (Device, *Memory) callconv(.c) c_int,

    fn load() ?Nvml {
        const h = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL) orelse return null;
        var n = Nvml{
            .handle = h,
            .init = undefined,
            .shutdown = undefined,
            .getCount = undefined,
            .getHandle = undefined,
            .getName = undefined,
            .getTemp = undefined,
            .getPower = undefined,
            .getUtil = undefined,
            .getMemory = undefined,
        };
        n.init = lookup(@TypeOf(n.init), h, "nvmlInit_v2") orelse return null;
        n.shutdown = lookup(@TypeOf(n.shutdown), h, "nvmlShutdown") orelse return null;
        n.getCount = lookup(@TypeOf(n.getCount), h, "nvmlDeviceGetCount_v2") orelse return null;
        n.getHandle = lookup(@TypeOf(n.getHandle), h, "nvmlDeviceGetHandleByIndex_v2") orelse return null;
        n.getName = lookup(@TypeOf(n.getName), h, "nvmlDeviceGetName") orelse return null;
        n.getTemp = lookup(@TypeOf(n.getTemp), h, "nvmlDeviceGetTemperature") orelse return null;
        n.getPower = lookup(@TypeOf(n.getPower), h, "nvmlDeviceGetPowerUsage") orelse return null;
        n.getUtil = lookup(@TypeOf(n.getUtil), h, "nvmlDeviceGetUtilizationRates") orelse return null;
        n.getMemory = lookup(@TypeOf(n.getMemory), h, "nvmlDeviceGetMemoryInfo") orelse return null;
        return n;
    }
};

/// One reading per GPU. Null when NVML is unavailable or has no devices.
/// NVML is loaded and initialized once, not once per GPU.
pub fn readAll(allocator: std.mem.Allocator) ?[]Readings {
    const n = Nvml.load() orelse return null;
    if (n.init() != OK) return null;
    defer _ = n.shutdown();

    var count: c_uint = 0;
    if (n.getCount(&count) != OK or count == 0) return null;
    const out = allocator.alloc(Readings, count) catch return null;
    for (out, 0..) |*entry, i| {
        entry.* = readOne(n, allocator, @intCast(i));
    }
    return out;
}

fn readOne(n: Nvml, allocator: std.mem.Allocator, index: c_uint) Readings {
    var dev: Device = null;
    if (n.getHandle(index, &dev) != OK) return .{ .index = index };

    var out = Readings{ .index = index };
    var name: [256]u8 = undefined;
    if (n.getName(dev, &name, @intCast(name.len)) == OK)
        out.name = allocator.dupe(u8, std.mem.sliceTo(&name, 0)) catch "";

    var temp: c_uint = 0;
    if (n.getTemp(dev, NVML_TEMPERATURE_GPU, &temp) == OK) out.temperature_c = temp;
    var mw: c_uint = 0;
    if (n.getPower(dev, &mw) == OK) out.power_w = @as(f64, @floatFromInt(mw)) / 1000.0;
    var util: Utilization = undefined;
    if (n.getUtil(dev, &util) == OK) {
        out.gpu_util_pct = util.gpu;
        out.mem_util_pct = util.memory;
    }
    var mem: Memory = undefined;
    if (n.getMemory(dev, &mem) == OK) {
        out.memory_total_mb = mem.total / (1024 * 1024);
        out.memory_used_mb = mem.used / (1024 * 1024);
    }
    var count: c_uint = 0;
    if (n.getCount(&count) == OK) out.device_count = count;
    return out;
}
