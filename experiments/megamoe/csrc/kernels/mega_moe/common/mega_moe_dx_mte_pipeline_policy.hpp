// Opt-in EP64 dX row-copy pipeline. No change to row ownership or ordering.
#pragma once
#include <cstdint>
#include "kernel_operator.h"

#ifndef DEEPEP_MEGAMOE_W8A8_DX_MTE_PIPELINE
#define DEEPEP_MEGAMOE_W8A8_DX_MTE_PIPELINE 0
#endif

namespace MegaMoeDxMtePipeline {
constexpr uint32_t kSlotBytes = 16384;
constexpr uint32_t kSlots = 2;

__host_aicore__ constexpr bool Enabled(uint32_t world, uint32_t tokens, uint32_t hidden,
                                      uint32_t ffn, uint32_t topk, uint32_t experts, uint32_t workers,
                                      bool savedMx, bool shared, bool replay, bool dispatchBf16,
                                      uint32_t transportMask)
{
    return DEEPEP_MEGAMOE_W8A8_DX_MTE_PIPELINE && world == 64 && tokens == 4096 && hidden == 7168 &&
           ffn == 2560 && topk == 8 && (experts == 4 || experts == 8) && workers == 32 &&
           savedMx && shared && replay && !dispatchBf16 && transportMask == 12;
}
}  // namespace MegaMoeDxMtePipeline
