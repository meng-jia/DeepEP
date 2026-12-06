"""Run the production dX sender against delayed host DMA; never initializes an NPU."""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
KERNEL = ROOT / "experiments/megamoe/csrc/kernels/mega_moe"


@pytest.fixture(scope="module", params=["default", "on"])
def sender_binary(request, tmp_path_factory):
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if compiler:
        command = [compiler]
    elif importlib.util.find_spec("ziglang"):
        command = [sys.executable, "-m", "ziglang", "c++"]
    else:
        pytest.skip("Requires a C++17 host compiler")
    work = tmp_path_factory.mktemp("dx-mte-" + request.param)
    # Compile the actual helper AND its caller; only unrelated dP/UDMA code is omitted.
    source = (KERNEL / "stage/mega_moe_w8a8_send_backward.hpp").read_text(encoding="utf-8")
    begin = source.index("template <typename Slot>\n")
    end = source.index("__aicore__ inline void FusedTrain::SendDpRows", begin)
    (work / "sender.inc").write_text(source[begin:end], encoding="utf-8")
    (work / "kernel_operator.h").write_text(
        "#pragma once\n#define __host_aicore__\n", encoding="utf-8"
    )
    (work / "main.cpp").write_text(HARNESS, encoding="utf-8")
    binary = work / ("sender.exe" if os.name == "nt" else "sender")
    defines = ["-DDEEPEP_MEGAMOE_W8A8_DX_MTE_PIPELINE=1"] if request.param == "on" else []
    result = subprocess.run(
        command + ["-std=c++17", "-O0", *defines, "-I", str(work), "-I", str(KERNEL / "common"),
                   str(work / "main.cpp"), "-o", str(binary)],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return binary


def run_case(binary, *args):
    result = subprocess.run([str(binary), *map(str, args)], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "PASS"


@pytest.mark.parametrize("rows", [0, 1, 2, 3, 8])
def test_real_helper_delayed_dma_bytes_reuse_and_drain(sender_binary, rows):
    run_case(sender_binary, "rows", rows)


def test_repeated_peer_segments_leave_no_live_slots_or_events(sender_binary):
    run_case(sender_binary, "repeated")


def test_real_sender_remote_local_and_single_row_fallback(sender_binary):
    run_case(sender_binary, "caller")


def test_real_policy_default_off_four_eight_experts_and_negative_gates(sender_binary):
    run_case(sender_binary, "policy")


HARNESS = r'''
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "mega_moe_dx_mte_pipeline_policy.hpp"
#define __aicore__
#define __gm__
void require(bool value, const char* reason) { if (!value) throw std::runtime_error(reason); }
namespace AscendC { enum class CacheMode { CACHE_MODE_DISABLE }; }
enum class TPosition { VECIN };
enum class HardEvent { S_MTE2, V_MTE2, MTE3_MTE2, MTE2_MTE3, MTE3_S };
using TEventID = unsigned;
constexpr TEventID EVENT_ID0 = 0, EVENT_ID1 = 1;
constexpr uint32_t rowBytes = 14336, slotBytes = 16384;
struct Event { bool armed = false; size_t through = 0; };
struct Dma { uint8_t* gm; size_t offset, bytes; };
struct Model {
    std::array<uint8_t, 65536> ub{};
    std::array<bool, 2> writing{};
    std::array<Event, 2> loaded{}, released{};
    std::vector<Dma> reads, writes;
    size_t readDone = 0, writeDone = 0;
    unsigned entry = 0, calls = 0, finishes = 0, overlapReads = 0, peakWrites = 0, eventMask = 0;
    bool active = false;
    void checkQuiet() const {
        require(readDone == reads.size() && writeDone == writes.size(), "DMA escaped helper");
        for (unsigned s = 0; s < 2; ++s)
            require(!writing[s] && !loaded[s].armed && !released[s].armed, "slot/event escaped helper");
    }
    void readThrough(size_t count) {
        while (readDone < count) {
            const auto& d = reads[readDone++];
            require(!writing[d.offset / slotBytes], "MTE2 overwrote live MTE3 source");
            std::memcpy(ub.data() + d.offset, d.gm, d.bytes);
        }
    }
    void writeThrough(size_t count) {
        while (writeDone < count) {
            const auto& d = writes[writeDone++];
            // Intentionally read UB only on completion, not when the DMA is submitted.
            std::memcpy(d.gm, ub.data() + d.offset, d.bytes);
            writing[d.offset / slotBytes] = false;
        }
    }
} model;
template <typename T> struct GlobalTensor {
    T* ptr = nullptr;
    void SetGlobalBuffer(T* value) { ptr = value; }
    void SetL2CacheHint(AscendC::CacheMode mode) {
        require(mode == AscendC::CacheMode::CACHE_MODE_DISABLE, "cache policy changed");
    }
    GlobalTensor operator[](uint64_t index) const { GlobalTensor result; result.ptr = ptr + index; return result; }
};
template <typename T> struct LocalTensor {
    size_t offset, elements;
    LocalTensor(TPosition, size_t byteOffset, size_t count) : offset(byteOffset), elements(count) {
        require(offset + count * sizeof(T) <= 32768, "buffer overlaps route records at 32KiB");
    }
    LocalTensor operator[](size_t index) const {
        require(index <= elements, "local offset out of range");
        return {TPosition::VECIN, offset + index * sizeof(T), elements - index};
    }
};
struct DataCopyExtParams { uint32_t blocks, bytes, srcStride, dstStride, reserved; };
template <typename T> struct DataCopyPadExtParams { bool enabled; uint32_t left, right; T value; };
void checkCopy(const LocalTensor<uint8_t>& local, const DataCopyExtParams& p) {
    require(model.active && model.entry == 7, "missing S/V/MTE3-to-MTE2 entry fence");
    require(p.blocks == 1 && p.bytes == rowBytes && p.srcStride == 0 && p.dstStride == 0,
            "row-copy shape or stride changed");
    require(local.offset % slotBytes == 0 && local.offset + p.bytes <= 32768 && p.bytes <= local.elements,
            "row exceeds its low-UB slot");
}
void DataCopyPad(LocalTensor<uint8_t> local, GlobalTensor<uint8_t> source,
                 DataCopyExtParams p, DataCopyPadExtParams<uint8_t> pad) {
    checkCopy(local, p);
    require(!pad.enabled, "padding unexpectedly enabled");
    require(!model.writing[local.offset / slotBytes], "slot reused before MTE3 completion event");
    if (model.writeDone < model.writes.size()) ++model.overlapReads;
    model.reads.push_back({source.ptr, local.offset, p.bytes});
}
void DataCopyPad(GlobalTensor<uint8_t> target, LocalTensor<uint8_t> local, DataCopyExtParams p) {
    checkCopy(local, p);
    require(model.readDone == model.reads.size(), "MTE3 started before MTE2 completion");
    const auto slot = local.offset / slotBytes;
    require(!model.writing[slot], "two MTE3 writers own one slot");
    model.writing[slot] = true;
    model.writes.push_back({target.ptr, local.offset, p.bytes});
    const unsigned pending = unsigned(model.writing[0]) + unsigned(model.writing[1]);
    model.peakWrites = std::max(model.peakWrites, pending);
}
template <HardEvent event> void SetFlag(TEventID id) {
    require(id <= 1, "pipeline touched another owner's event");
    model.eventMask |= 1U << id;
    if constexpr (event == HardEvent::MTE2_MTE3) {
        require(!model.loaded[id].armed, "load event overwritten before wait");
        model.loaded[id] = {true, model.reads.size()};
    } else if constexpr (event == HardEvent::MTE3_MTE2) {
        require(!model.released[id].armed, "release event overwritten before wait");
        model.released[id] = {true, model.writes.size()};
    } else { require(false, "unexpected event family"); }
}
template <HardEvent event> void WaitFlag(TEventID id) {
    require(id <= 1, "pipeline touched another owner's event");
    if constexpr (event == HardEvent::MTE2_MTE3) {
        require(model.loaded[id].armed, "wait on absent load event");
        model.readThrough(model.loaded[id].through);
        model.loaded[id].armed = false;
    } else if constexpr (event == HardEvent::MTE3_MTE2) {
        require(model.released[id].armed, "wait on absent/already-consumed release event");
        model.writeThrough(model.released[id].through);
        model.released[id].armed = false;
    } else { require(false, "unexpected wait family"); }
}
template <HardEvent event> void SyncFunc() {
    if constexpr (event == HardEvent::S_MTE2) {
        require(!model.active, "sender scopes overlap");
        model.checkQuiet();
        model.active = true;
        model.entry = 1;  // Retire the preceding scalar low-UB writer.
        ++model.calls;
    } else if constexpr (event == HardEvent::V_MTE2) {
        require(model.active, "missing scalar entry fence");
        model.entry |= 2;  // Retire the preceding vector low-UB writer.
    } else if constexpr (event == HardEvent::MTE3_MTE2) {
        require(model.active && model.readDone == model.reads.size(), "unexpected mid-ring global fence");
        model.entry |= 4;  // Retire the preceding stage's DMA low-UB reader.
    } else if constexpr (event == HardEvent::MTE3_S) {
        require(model.active, "unexpected exit fence");
        // Global sync cannot replace consuming the two per-slot release events.
        model.checkQuiet();
        model.active = false;
        ++model.finishes;
    } else { require(false, "unexpected synchronous event"); }
}

// Minimal surrounding class needed to compile the unchanged production caller.
using bfloat16_t = uint16_t;
constexpr int kSaveMxFp8 = 1;
uint32_t GetBlockNum() { return 32; }
uint8_t* Addr(uint64_t address) { return reinterpret_cast<uint8_t*>(address); }
int32_t I32(uint64_t address, uint64_t index) { return reinterpret_cast<int32_t*>(address)[index]; }
struct MegaMoeTrainTimer { enum { AIV_BW_COMBINE }; };
struct MegaMoeTrainTimerPassiveScope {
    template <typename... T> MegaMoeTrainTimerPassiveScope(T...) {}
};
struct Args {
    uint32_t world = 64, tokens = 4096, hidden = 7168, ffn = 2560, topk = 8, experts = 4;
    uint32_t rank = 0, mapStride = 3, udmaStages = 12;
    int saveMode = kSaveMxFp8;
    struct { uint64_t w1 = 1; } shared;
    uint64_t replaySourceX = 1, packedY = 0, maps = 0;
    bool dispatchBf16 = false;
};
struct FusedTrain {
    Args a;
    struct { uint64_t result = 0; } peer;
    void* timer_ = nullptr;
    std::array<uint8_t*, 3> peers{};
    unsigned copyCalls = 0;
    uint32_t Begin(uint32_t) { return 0; }
    uint8_t* Peer(uint32_t rank, uint64_t offset) { return peers.at(rank) + offset; }
    void Copy(uint64_t dst, uint64_t src, uint64_t bytes) {
        require(!model.active, "fallback entered with a live pipeline");
        model.checkQuiet();
        ++copyCalls;
        std::memcpy(reinterpret_cast<void*>(dst), reinterpret_cast<void*>(src), bytes);
    }
    void SendDxRows(uint32_t expert, uint32_t row, uint32_t rows);
};
#include "sender.inc"

std::vector<uint8_t> makeSource() {
    std::vector<uint8_t> result(64 * rowBytes);
    for (size_t i = 0; i < result.size(); ++i) result[i] = uint8_t((i * 13 + (i / rowBytes) * 17) % 251);
    return result;
}
std::vector<uint8_t> blank() { return std::vector<uint8_t>(64 * rowBytes, 0xCD); }
uint64_t destinationSlot(uint32_t row) { return (uint64_t(row) * 13 + 7) % 61; }
void reset() { model = {}; model.ub.fill(0xA7); }
void checkDone() {
    model.checkQuiet();
    require(!model.active && model.calls == model.finishes, "scope not completed");
    require(std::all_of(model.ub.begin() + 32768, model.ub.end(), [](auto b) { return b == 0xA7; }),
            "high UB metadata/WQE clobbered");
}
void expectedRows(std::vector<uint8_t>& expected, const std::vector<uint8_t>& src, uint32_t first, uint32_t rows) {
    for (uint32_t i = 0; i < rows; ++i)
        std::memcpy(expected.data() + destinationSlot(first + i) * rowBytes,
                    src.data() + uint64_t(first + i) * rowBytes, rowBytes);
}
void rowsCase(unsigned rows) {
    reset();
    auto src = makeSource(), dst = blank(), expected = dst;
    expectedRows(expected, src, 3, rows);
    SendDxMtePipelinedRows(dst.data(), src.data(), rowBytes, 3, rows, destinationSlot);
    checkDone();
    require(dst == expected, "destination bytes differ from serial copy or untouched slots changed");
    require(src == makeSource(), "source modified");
    require(model.reads.size() == rows && model.writes.size() == rows, "row dropped or duplicated");
    require(model.calls == (rows != 0), "zero-row call issued work");
    require(model.eventMask == (rows == 0 ? 0U : rows == 1 ? 1U : 3U), "wrong active event set");
    if (rows > 1) require(model.peakWrites == 2 && model.overlapReads > 0, "no two-slot overlap exercised");
    for (unsigned i = 0; i < rows; ++i) {
        require(model.reads[i].gm == src.data() + uint64_t(3 + i) * rowBytes, "source order changed");
        require(model.writes[i].gm == dst.data() + destinationSlot(3 + i) * rowBytes, "target order changed");
    }
}
void repeatedCase() {
    reset();
    auto src = makeSource(), a = blank(), b = blank(), ea = a, eb = b;
    for (const auto& part : std::array<std::array<unsigned, 3>, 4>{{{{0, 2, 3}}, {{1, 5, 1}}, {{0, 6, 8}}, {{1, 14, 2}}}}) {
        auto& dst = part[0] ? b : a;
        auto& expected = part[0] ? eb : ea;
        expectedRows(expected, src, part[1], part[2]);
        SendDxMtePipelinedRows(dst.data(), src.data(), rowBytes, part[1], part[2], destinationSlot);
        checkDone();
        require(dst == expected, "repeated peer segment used stale slot/event state");
    }
    require(model.calls == 4 && a == ea && b == eb, "repeated peer results differ");
}
void callerCase() {
    for (unsigned experts : {4U, 8U}) {
        reset();
        auto src = makeSource();
        std::array<std::vector<uint8_t>, 3> dst{blank(), blank(), blank()}, expected = dst;
        std::vector<int32_t> maps(64 * 3);
        const std::array<unsigned, 8> ranks{1, 1, 1, 0, 0, 2, 1, 1};
        for (unsigned i = 0; i < ranks.size(); ++i) {
            const unsigned row = 2 + i;
            const auto slot = destinationSlot(row);
            maps[row * 3] = ranks[i]; maps[row * 3 + 1] = int32_t(slot / 8); maps[row * 3 + 2] = int32_t(slot % 8);
            std::memcpy(expected[ranks[i]].data() + slot * rowBytes, src.data() + uint64_t(row) * rowBytes, rowBytes);
        }
        FusedTrain sender;
        sender.a.experts = experts;
        sender.a.packedY = reinterpret_cast<uint64_t>(src.data());
        sender.a.maps = reinterpret_cast<uint64_t>(maps.data());
        for (unsigned rank = 0; rank < 3; ++rank) sender.peers[rank] = dst[rank].data();
        sender.SendDxRows(0, 2, ranks.size());
        checkDone();
        require(dst == expected, "production caller changed peer/row/slot mapping");
        constexpr bool enabled = DEEPEP_MEGAMOE_W8A8_DX_MTE_PIPELINE;
        require(model.calls == (enabled ? 2U : 0U), "remote/multirow call guard wrong");
        require(sender.copyCalls == (enabled ? 3U : 8U), "local/single-row/OFF fallback wrong");
    }
}
struct Config {
    unsigned world = 64, tokens = 4096, hidden = 7168, ffn = 2560, topk = 8, experts = 4, workers = 32, mask = 12;
    bool saved = true, shared = true, replay = true, bf16 = false;
    bool enabled() const { return MegaMoeDxMtePipeline::Enabled(world, tokens, hidden, ffn, topk, experts, workers,
                                                               saved, shared, replay, bf16, mask); }
};
void policyCase() {
    constexpr bool built = DEEPEP_MEGAMOE_W8A8_DX_MTE_PIPELINE;
    require(MegaMoeDxMtePipeline::kSlotBytes == slotBytes && MegaMoeDxMtePipeline::kSlots == 2, "buffer contract changed");
    for (auto experts : {4U, 8U}) { Config c; c.experts = experts; require(c.enabled() == built, "4/8-expert gate wrong"); }
    for (auto member : {&Config::world, &Config::tokens, &Config::hidden, &Config::ffn, &Config::topk,
                        &Config::workers, &Config::mask}) {
        Config c; c.*member += 1; require(!c.enabled(), "shape/transport gate accepted invalid configuration");
    }
    for (unsigned expert : {0U, 1U, 2U, 3U, 5U, 16U}) {
        Config c; c.experts = expert; require(!c.enabled(), "unsupported expert count admitted");
    }
    for (auto member : {&Config::saved, &Config::shared, &Config::replay, &Config::bf16}) {
        Config c; c.*member = !(c.*member); require(!c.enabled(), "semantic gate accepted invalid configuration");
    }
}
int main(int argc, char** argv) {
    try {
        require(argc >= 2, "missing test case");
        const std::string command = argv[1];
        if (command == "rows") { require(argc == 3, "missing rows"); rowsCase(unsigned(std::stoul(argv[2]))); }
        else if (command == "repeated") repeatedCase();
        else if (command == "caller") callerCase();
        else if (command == "policy") policyCase();
        else require(false, "unknown test case");
        std::cout << "PASS\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
'''
