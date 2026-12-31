// mem_pressure.hpp (STRATA_PSI_PARK_PCT, STRATA_PSI_SHED): PSI text, the cgroup's file, the switches' values and the two rules on
// fixture files.  CPU only; reads no real /proc file.
#include "strata/platform/mem_pressure.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

using namespace strata::platform;

static int checks = 0, bad = 0;
static void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::printf("FAIL %s\n", label); ++bad; }
}
static bool same(double a, double b) { return std::fabs(a - b) < 1e-9; }
static bool reads(const std::string& text, double want) {
    const auto v = psi_some_avg10(text);
    return v.has_value() && same(*v, want);
}

static void write_file(const std::filesystem::path& p, const std::string& text) {
    std::filesystem::create_directories(p.parent_path());
    std::ofstream(p, std::ios::binary | std::ios::trunc) << text;
}

int main() {
    // 1. the PSI text
    check(reads("some avg10=12.34 avg60=5.00 avg300=1.25 total=987654321\nfull avg10=3.50 avg60=1.00 avg300=0.10 total=12345\n", 12.34),
          "text: the some line's avg10");
    check(reads("full avg10=3.50 avg60=1.00 avg300=0.10 total=1\nsome avg10=0.00 avg60=0.00 avg300=0.00 total=0\n", 0.0),
          "text: the full line is not the some line");
    check(reads("garbage\nsome avg10=99.99 avg60=50 avg300=10 total=18446744073709551615\r\n", 99.99), "text: CRLF and a junk line");
    check(!psi_some_avg10(""), "text: empty");
    check(!psi_some_avg10("full avg10=1.00 avg60=0 avg300=0 total=5\n"), "text: no some line");
    check(!psi_some_avg10("some avg10=abc avg60=0 avg300=0 total=5\n"), "text: avg10 not a number");
    check(!psi_some_avg10("some avg60=1.0 avg300=0 total=5\n"), "text: no avg10");

    // 2. the cgroup's file
    check(cgroup_memory_pressure_path("0::/user.slice/user@1000.service/app.slice/run-x.scope\n", "/sys/fs/cgroup") ==
              "/sys/fs/cgroup/user.slice/user@1000.service/app.slice/run-x.scope/memory.pressure", "cgroup: v2 path");
    check(cgroup_memory_pressure_path("0::/\n", "/r") == "/r/memory.pressure", "cgroup: the root group");
    check(cgroup_memory_pressure_path("12:memory:/a\n11:cpu:/a\n0::/b\n", "/r") == "/r/b/memory.pressure", "cgroup: hybrid v1+v2");
    check(cgroup_memory_pressure_path("12:memory:/a\n", "/r").empty(), "cgroup: v1 only: none");
    check(cgroup_memory_pressure_path("", "/r").empty(), "cgroup: empty: none");

    // 3. the switches' values and the rule
    check(same(pressure_percent(nullptr), 0) && same(pressure_percent(""), 0) && same(pressure_percent("0"), 0) &&
          same(pressure_percent("-5"), 0) && same(pressure_percent("150"), 0) && same(pressure_percent("abc"), 0) &&
          same(pressure_percent("20x"), 0) && same(pressure_percent("nan"), 0), "switch: everything else is off");
    check(same(pressure_percent("25"), 25) && same(pressure_percent("0.5"), 0.5) && same(pressure_percent("100"), 100), "switch: a percentage");
    check(!pressure_trips(99.0, 0.0) && !pressure_trips(99.0, -1.0), "rule: off never trips");
    check(pressure_trips(20.0, 20.0) && pressure_trips(35.5, 20.0) && !pressure_trips(19.9, 20.0), "rule: at or above the figure");
    check(!pressure_trips(-1.0, 0.5), "rule: no figure read does not trip");

    // 4. both rules on fixture files
    const auto dir = std::filesystem::temp_directory_path() /
                     ("strata_psi_test_" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto group = dir / "cg" / "scope.x" / "memory.pressure";
    write_file(dir / "memory", "some avg10=2.00 avg60=1 avg300=0 total=1000\nfull avg10=0 avg60=0 avg300=0 total=0\n");
    write_file(dir / "self_cgroup", "0::/scope.x\n");
    write_file(group, "some avg10=35.50 avg60=10 avg300=2 total=5000\n");
    ConversationPressure::Paths paths;
    paths.system = (dir / "memory").string();
    paths.self_cgroup = (dir / "self_cgroup").string();
    paths.cgroup_root = (dir / "cg").string();
    std::string why;
    const ConversationPressure off(nullptr, "0", paths);
    check(!off.usable() && !off.blocks_parking(why) && !off.sheds(why) && why.empty(), "off: no file is looked at, nothing trips");
#if defined(__linux__)
    const ConversationPressure both("30", "40", paths);
    check(both.usable() && both.blocks_parking(why), "park: the cgroup's 35.5% is at or above 30%");
    check(why == "memory pressure, some avg10: system 2.0% / cgroup 35.5%, limit 30%", "park: the reason names both figures");
    check(!both.sheds(why), "shed: 35.5% is below 40%");
    write_file(group, "some avg10=40.00 avg60=10 avg300=2 total=5000\n");
    check(both.sheds(why) && both.blocks_parking(why), "both: the files are read again at each call");
    const ConversationPressure shed_only(nullptr, "10", paths);
    check(shed_only.sheds(why) && !shed_only.blocks_parking(why), "shed alone: parking is not touched");
    std::filesystem::remove(group);
    check(!both.sheds(why) && !both.blocks_parking(why), "the cgroup's file is gone: the system's 2% decides");
    ConversationPressure::Paths none;
    none.system = (dir / "missing").string();
    none.self_cgroup = (dir / "missing2").string();
    none.cgroup_root = (dir / "missing3").string();
    const ConversationPressure blind("1", "1", none);
    check(!blind.usable() && !blind.sheds(why) && !blind.blocks_parking(why), "no PSI file: nothing happens");
#else
    const ConversationPressure both("30", "40", paths);
    check(!both.usable() && !both.blocks_parking(why) && !both.sheds(why), "no PSI off Linux");
#endif
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::printf(bad == 0 ? "mem_pressure_test: %d checks passed\n" : "mem_pressure_test: %d checks, failures above\n", checks);
    return bad == 0 ? 0 : 1;
}
