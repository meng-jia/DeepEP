// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// W8A8 training-only ping-pong DMA; preserve the existing FP32 route order
// and the separate routed/shared BF16 rounding boundaries.
#pragma once
#include "common/mega_moe_w8a8_unpermute_layout.hpp"

namespace MegaMoeImpl {
// BF16 -> FP32 conversion is exact. Keep one FP32 add per route in its
// original position while avoiding the temporary FP32 UB round trip.
__simd_vf__ inline void AccumulateW8A8RouteVF(__ubuf__ float* sum, __ubuf__ bfloat16_t* input,
                                             uint32_t length, bool first)
{
    static constexpr Reg::CastTrait cast = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                     Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    uint32_t remaining = length;
    for (uint16_t i = 0; i < (length + 63U) / 64U; ++i) {
        auto mask = Reg::UpdateMask<float>(remaining);
        Reg::RegTensor<bfloat16_t> raw;
        Reg::RegTensor<float> value, prior, result;
        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw, input + i * 64U);
        Reg::Cast<float, bfloat16_t, cast>(value, raw, mask);
        if (first) {
            Reg::DataCopy(sum + i * 64U, value, mask);
        } else {
            Reg::DataCopy(prior, sum + i * 64U);
            Reg::Add(result, prior, value, mask);
            Reg::DataCopy(sum + i * 64U, result, mask);
        }
    }
}
template <bool SharedL2Bypass, bool Full8, bool Lookahead = false>
__aicore__ inline void UnpermuteW8A8PipelinedImpl(const TokenUnpermuteConfig& context,
                                             const MoeStageCommonConfig& common, const Params& params)
{
    if constexpr (g_coreType == AIC) return;
    static_assert(!Full8 || SharedL2Bypass);
    static_assert(!Lookahead || (Full8 && SharedL2Bypass));
    using Full8Layout = typename std::conditional<Lookahead, W8A8UnpermuteLookaheadLayout,
                                                  W8A8UnpermuteFull8Layout>::type;
    using Layout = typename std::conditional<Full8, Full8Layout, W8A8UnpermuteLayout>::type;
    constexpr uint32_t width = Layout::width;
    // Two legacy or eight full8 route inputs (plus optional shared8), one FP32 scratch,
    // two FP32 sums and two BF16 outputs; retired routing scratch is not live.
    static_assert(Layout::bytes <= Catlass::Arch::Ascend950::UB_SIZE);
    const auto range = TilingByJobContext(common.tokenNum, context.job.jobIndex, context.job.totalJobs, 1U);
    LocalTensor<float> temp{TPosition::VECCALC, Layout::temp, width};
    GlobalTensor<bfloat16_t> source, output, shared;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.peermemInfo.combineSendPtr));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.y2GmAddr));
    shared.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(context.sharedOutput));
    // EP16 preserves the default path's shared producer/consumer cache contract.
    // Keep the historical EP8 opt-in unchanged.
    if constexpr (SharedL2Bypass) shared.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    int32_t readyGroup = -1;
    for (uint32_t item = 0; item < range.count; ++item) {
        const uint32_t token = range.start + item, slot = item & 1U;
        const auto outId = slot ? EVENT_ID1 : EVENT_ID0;
        const bool hasNext = item + 1U < range.count;
        LocalTensor<float> sum{TPosition::VECCALC, Layout::sums + slot * Layout::fp32Bytes, width};
        LocalTensor<bfloat16_t> result{TPosition::VECOUT, Layout::outputs + slot * Layout::bf16Bytes, width};
        if constexpr (Full8) {
            for (uint32_t group = 0; group < Layout::eventSlots; ++group) {
                // Only the prologue loads its own prefix. Later prefixes were
                // retired by the preceding token's shared MTE2_V0 wait.
                if constexpr (Lookahead) {
                    if (group == 0 && item != 0) continue;
                }
                const auto id = group ? EVENT_ID1 : EVENT_ID0;
                WaitFlag<HardEvent::V_MTE2>(id);
                for (uint32_t route = 0; route < Layout::routesPerGroup; ++route) {
                    const uint32_t k = group * Layout::routesPerGroup + route;
                    LocalTensor<bfloat16_t> input{TPosition::VECIN, k * Layout::bf16Bytes, width};
                    DataCopy(input, source[(uint64_t(token) * common.topK + k) * common.tokenHiddenDim],
                             common.tokenHiddenDim);
                }
                // One ready publication covers four ordered MTE2 transfers.
                SetFlag<HardEvent::MTE2_V>(id);
            }
        } else {
            for (uint32_t k = 0; k < 2U; ++k) {
                const auto id = k ? EVENT_ID1 : EVENT_ID0;
                LocalTensor<bfloat16_t> input{TPosition::VECIN, k * Layout::bf16Bytes, width};
                WaitFlag<HardEvent::V_MTE2>(id);
                DataCopy(input, source[(uint64_t(token) * common.topK + k) * common.tokenHiddenDim],
                         common.tokenHiddenDim);
                SetFlag<HardEvent::MTE2_V>(id);
            }
        }
        WaitFlag<HardEvent::MTE3_V>(outId);
        if constexpr (Full8) {
            for (uint32_t group = 0; group < Layout::eventSlots; ++group) {
                const auto id = group ? EVENT_ID1 : EVENT_ID0;
                if constexpr (Lookahead) {
                    if (group != 0 || item == 0) WaitFlag<HardEvent::MTE2_V>(id);
                } else {
                    WaitFlag<HardEvent::MTE2_V>(id);
                }
                for (uint32_t route = 0; route < Layout::routesPerGroup; ++route) {
                    const uint32_t k = group * Layout::routesPerGroup + route;
                    LocalTensor<bfloat16_t> input{TPosition::VECIN, k * Layout::bf16Bytes, width};
                    Cast(temp, input, RoundMode::CAST_NONE, common.tokenHiddenDim);
                    PipeBarrier<PIPE_V>();
                    AccumulateRoute<false>(sum, temp, common.tokenHiddenDim, k == 0);
                    PipeBarrier<PIPE_V>();
                }
                // All four input last readers and temp's reader have retired.
                SetFlag<HardEvent::V_MTE2>(id);
                if constexpr (Lookahead) {
                    if (group == 0 && hasNext) {
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                        for (uint32_t route = 0; route < Layout::routesPerGroup; ++route) {
                            LocalTensor<bfloat16_t> input{TPosition::VECIN, route * Layout::bf16Bytes, width};
                            DataCopy(input, source[(uint64_t(token + 1U) * common.topK + route) *
                                                  common.tokenHiddenDim], common.tokenHiddenDim);
                        }
                        // No prefix ready publication here. The later shared
                        // DMA plus MTE2_V0 retires this prefix in the same FIFO.
                    }
                }
            }
        } else {
            for (uint32_t k = 0; k < common.topK; ++k) {
                const uint32_t inputSlot = k & 1U;
                const auto id = inputSlot ? EVENT_ID1 : EVENT_ID0;
                LocalTensor<bfloat16_t> input{TPosition::VECIN, inputSlot * Layout::bf16Bytes, width};
                WaitFlag<HardEvent::MTE2_V>(id);
                if constexpr (SharedL2Bypass) {
                    // EP16 single-mechanism ablation: retain the ping-pong schedule,
                    // but use the baseline Cast/accumulation primitives. The common
                    // V fence below retires temp's last reader before its next use.
                    Cast(temp, input, RoundMode::CAST_NONE, common.tokenHiddenDim);
                    PipeBarrier<PIPE_V>();
                    AccumulateRoute<false>(sum, temp, common.tokenHiddenDim, k == 0);
                } else {
                    AccumulateW8A8RouteVF(reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr()),
                                            reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr()),
                                            common.tokenHiddenDim, k == 0);
                }
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(id);
                if (k + 2U < common.topK) {
                    WaitFlag<HardEvent::V_MTE2>(id);
                    DataCopy(input, source[(uint64_t(token) * common.topK + k + 2U) * common.tokenHiddenDim],
                             common.tokenHiddenDim);
                    SetFlag<HardEvent::MTE2_V>(id);
                }
            }
        }
        Cast(result, sum, RoundMode::CAST_RINT, common.tokenHiddenDim);
        if (context.sharedOutput) {
            const int32_t group = token / context.sharedDownRows;
            if (context.sharedDownReady && readyGroup != group) {
                WaitUntilGmFlagAtLeast(context.sharedDownReady + group * INT_CACHELINE,
                                       CeilDiv(common.tokenHiddenDim, 256U));
                readyGroup = group;
            }
            LocalTensor<bfloat16_t> input{TPosition::VECIN,
                Lookahead ? W8A8UnpermuteLookaheadLayout::shared : 0, width};
            if constexpr (Lookahead) {
                // Nonfinal tokens already consumed this credit for the next
                // prefix. Final tokens consume it only for their shared DMA.
                if (!hasNext) WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            } else {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
            DataCopy(input, shared[uint64_t(token) * common.tokenHiddenDim], common.tokenHiddenDim);
            // With lookahead this one wait also marks the next prefix ready.
            SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
            PipeBarrier<PIPE_V>();
            Cast(sum, result, RoundMode::CAST_NONE, common.tokenHiddenDim);
            Cast(temp, input, RoundMode::CAST_NONE, common.tokenHiddenDim);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, temp, common.tokenHiddenDim);
            PipeBarrier<PIPE_V>();
            Cast(result, sum, RoundMode::CAST_RINT, common.tokenHiddenDim);
            if constexpr (Lookahead) {
                // Keep the next prefix live until its k3 last reader. Its
                // credit return also follows this shared slot's last reader.
                if (!hasNext) SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
        }
        SetFlag<HardEvent::V_MTE3>(outId);
        WaitFlag<HardEvent::V_MTE3>(outId);
        DataCopy(output[uint64_t(token) * common.tokenHiddenDim], result, common.tokenHiddenDim);
        SetFlag<HardEvent::MTE3_V>(outId);
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

template <bool SharedL2Bypass = false, bool Lookahead = false>
__aicore__ inline void UnpermuteW8A8Pipelined(const TokenUnpermuteConfig& context,
                                             const MoeStageCommonConfig& common, const Params& params)
{
    if constexpr (g_coreType == AIC) return;
    static_assert(!Lookahead || SharedL2Bypass);
    if constexpr (SharedL2Bypass) {
        if (common.tokenHiddenDim == 7168 && common.topK == 8) {
            UnpermuteW8A8PipelinedImpl<true, true, Lookahead>(context, common, params);
            return;
        }
    }
    UnpermuteW8A8PipelinedImpl<SharedL2Bypass, false>(context, common, params);
}
} // namespace MegaMoeImpl
