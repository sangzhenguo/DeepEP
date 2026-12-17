// Optional Flash policy shared by Dispatch, both GEMMs and their consumers.
// The regular build folds every option back to the original schedule.
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__CCE_AICORE__)
#define FLASH_POLICY_INLINE __aicore__ inline
#else
#define FLASH_POLICY_INLINE inline
#endif

namespace MegaMoeOptimizedImpl {
namespace FlashPipeline {

template <class T>
FLASH_POLICY_INLINE bool Matches(const T& t)
{
    return t.epWorldSize == 64U && t.aicNum == 32U && t.blockAivNum == 64U &&
           t.h == 5120U && t.hiddenDim == 4608U && t.topK == 6U && t.sharedExpertNum == 1U &&
           (t.moeExpertPerRank == 6U || t.moeExpertPerRank == 7U) && t.variableTokenCounts == 0U &&
           t.bs > 0U && t.bs <= 1024U;
}

FLASH_POLICY_INLINE constexpr uint32_t WaveGroups(uint32_t original, uint32_t bs, bool eligible)
{
#ifdef EP64_WAVE_GROUPS
    static_assert(EP64_WAVE_GROUPS == 2 || EP64_WAVE_GROUPS == 3);
    if (eligible && bs <= 256U && original > EP64_WAVE_GROUPS) return EP64_WAVE_GROUPS;
#endif
    return original;
}

FLASH_POLICY_INLINE constexpr uint32_t BatchThreshold()
{
#ifdef EP64_BATCH_MIN
    static_assert(EP64_BATCH_MIN == 2 || EP64_BATCH_MIN == 3);
    return EP64_BATCH_MIN;
#else
    return 4U;
#endif
}

FLASH_POLICY_INLINE constexpr uint32_t RouteTag(uint32_t peer, uint32_t flat)
{
    return 0x80000000U | (peer << 16U) | flat;
}

// Shorten just the penultimate group. A 1..64 row tail becomes 65..128,
// leaving earlier groups and the total number of completion slots unchanged.
// The control builds use the same split points with an unshifted 256-row tile.
template <uint32_t TileM>
FLASH_POLICY_INLINE constexpr uint32_t SliceRows(uint32_t total, uint32_t begin, uint32_t limit, bool enabled)
{
#ifdef EP64_TAIL_FIRST
    static_assert(EP64_TAIL_FIRST == 192 || EP64_TAIL_FIRST == 256);
    const uint32_t tail = total % TileM;
    if (TileM == 256U && enabled && total > TileM && tail != 0U && tail <= 64U) {
        const uint32_t pair = total - tail - TileM;
        if (begin < pair) return limit < pair - begin ? limit : pair - begin;
        if (begin == pair && limit > EP64_TAIL_FIRST) return EP64_TAIL_FIRST;
    }
#endif
    return limit;
}

// Slice starts stay aligned except for the second half of a shifted tail.
// Only counters use this conversion. Activation/weight/output addresses always
// use the actual row. Never apply it to arbitrary owner sub-ranges.
template <uint32_t TileM>
FLASH_POLICY_INLINE constexpr uint32_t GroupSlot(uint32_t start)
{
#if defined(EP64_TAIL_FIRST) && EP64_TAIL_FIRST == 192
    return start / TileM + (start % TileM == 192U ? 1U : 0U);
#else
    return start / TileM;
#endif
}

}  // namespace FlashPipeline
}  // namespace MegaMoeOptimizedImpl
#undef FLASH_POLICY_INLINE
