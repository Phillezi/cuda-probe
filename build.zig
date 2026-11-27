const std = @import("std");

pub fn build(b: *std.Build) void {
    // Default to a portable x86-64 Linux baseline. `native` would bake this
    // build machine's CPU features (AVX2/BMI/etc.) into the binary and crash
    // with SIGILL on older servers. Override explicitly with -Dtarget=.
    const target = b.standardTargetOptions(.{ .default_target = .{
        .cpu_arch = .x86_64,
        .os_tag = .linux,
        .abi = .gnu,
        .cpu_model = .baseline,
    } });
    // ReleaseSafe by default; -Dfast drops runtime checks for a smaller,
    // slightly faster binary. Debug builds keep symbols.
    const fast = b.option(bool, "fast", "build with ReleaseFast") orelse false;
    const debug = b.option(bool, "debug", "build with DebugAllocator/symbols") orelse false;
    const optimize: std.builtin.OptimizeMode = if (debug)
        .Debug
    else if (fast)
        .ReleaseFast
    else
        .ReleaseSafe;

    const exe = b.addExecutable(.{
        .name = "cuda-probe",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    // libc is needed for dlopen()/dlsym(); the rest of the probe uses raw
    // syscalls so the service path stays small and predictable.
    if (b.option(bool, "strip", "strip debug symbols") orelse !debug)
        exe.root_module.strip = true;
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    const run_step = b.step("run", "Run cuda-probe");
    run_step.dependOn(&run_cmd.step);

    const tests = b.addTest(.{ .root_module = exe.root_module });
    const run_tests = b.addRunArtifact(tests);
    const test_step = b.step("test", "Run unit tests and fuzz targets");
    test_step.dependOn(&run_tests.step);

    // One fuzz target per pure parser/serializer
    inline for (.{ "cli", "http", "report" }) |name| {
        const ft = b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path("src/fuzz_" ++ name ++ ".zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }) });
        const run_ft = b.addRunArtifact(ft);
        test_step.dependOn(&run_ft.step);
    }
}
