/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MOE_DISTRIBUTE_DISPATCH_V2_A5_URMA_ROUTE_H
#define MOE_DISTRIBUTE_DISPATCH_V2_A5_URMA_ROUTE_H

#include "basic_api/kernel_basic_intf.h"

namespace MoeDistributeDispatchV2A5UrmaImpl {
using namespace AscendC;

constexpr uint32_t COUNT_LANES = 64;

template <typename T>
__simd_callee__ inline void UnpackMask32(Reg::MaskReg& output, Reg::MaskReg& input)
{
    if constexpr (sizeof(T) == 1) {
        Reg::MaskReg half;
        Reg::MaskUnPack<Reg::HighLowPart::LOWEST>(half, input);
        Reg::MaskUnPack<Reg::HighLowPart::LOWEST>(output, half);
    } else if constexpr (sizeof(T) == 2) {
        Reg::MaskUnPack<Reg::HighLowPart::LOWEST>(output, input);
    } else {
        output = input;
    }
}

template <typename T, CMPMODE CompareMode>
__simd_vf__ __aicore__ inline void SelectEntries(__ubuf__ T* input, __ubuf__ int32_t* output, uint32_t rows, T limit)
{
    Reg::RegTensor<T> values;
    Reg::RegTensor<int32_t> indices, packed;
    Reg::UnalignRegForStore cache;
    Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    for (uint32_t base = 0; base < rows; base += COUNT_LANES) {
        uint32_t count = rows - base < COUNT_LANES ? rows - base : COUNT_LANES;
        auto valid = Reg::UpdateMask<T>(count);
        Reg::LoadAlign(values, input + base);
        Reg::MaskReg selected, normalized;
        Reg::CompareScalar<T, CompareMode>(selected, values, limit, valid);
        Reg::Arange(indices, static_cast<int32_t>(base));
        UnpackMask32<T>(normalized, selected);
        Reg::GatherMask<int32_t, Reg::GatherMaskMode::STORE_REG>(packed, indices, normalized);
        Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(output, packed, cache);
    }
    Reg::StoreUnAlignPost(output, cache);
}

// 每个位置对应一个独立的 bit，选中位置的权值相加即可得到位图，不会产生进位。
using RouteBits = Reg::RegTensor<uint32_t>;

__simd_callee__ inline void GetRouteMask(RouteBits& bitMask, RouteBits& weight, Reg::MaskReg& selected)
{
    RouteBits sum;
    auto all = Reg::CreateMask<uint32_t>();
    Reg::ReduceSum(sum, weight, selected);
    Reg::Duplicate<uint32_t, Reg::HighLowPart::LOWEST>(bitMask, sum, all);
}

__simd_callee__ inline void CountBitsPerByte(RouteBits& bits)
{
    RouteBits shift, mask;
    auto all = Reg::CreateMask<uint32_t>();
    Reg::Duplicate(mask, 0x55555555U);
    Reg::ShiftRights(shift, bits, int16_t{1}, all);
    Reg::And(shift, shift, mask, all);
    Reg::Sub(bits, bits, shift, all);
    Reg::Duplicate(mask, 0x33333333U);
    Reg::ShiftRights(shift, bits, int16_t{2}, all);
    Reg::And(shift, shift, mask, all);
    Reg::And(bits, bits, mask, all);
    Reg::Add(bits, bits, shift, all);
    Reg::Duplicate(mask, 0x0f0f0f0fU);
    Reg::ShiftRights(shift, bits, int16_t{4}, all);
    Reg::Add(bits, bits, shift, all);
    Reg::And(bits, bits, mask, all);
}

// 同一专家只由首次出现的位置写回计数。
__simd_callee__ inline Reg::MaskReg CalSameExpertCnt(RouteBits& counts, RouteBits& low, RouteBits& high,
                                                     RouteBits& weight, Reg::MaskReg& valid)
{
    Reg::MaskReg firstMatch;
    RouteBits before, earlier, word, zero, ones;
    auto all = Reg::CreateMask<uint32_t>();
    uint32_t halfWidth = 32;
    auto lower = Reg::UpdateMask<uint32_t>(halfWidth);
    Reg::Duplicate(ones, UINT32_MAX);
    Reg::Duplicate(zero, 0U);
    Reg::Adds(before, weight, UINT32_MAX, all);
    Reg::Select(earlier, before, ones, lower);
    Reg::And(earlier, earlier, low, all);
    Reg::Select(word, zero, before, lower);
    Reg::And(word, word, high, all);
    Reg::Or(earlier, earlier, word, all);
    Reg::Compares<uint32_t, CMPMODE::EQ>(firstMatch, earlier, 0U, valid);
    CountBitsPerByte(low);
    CountBitsPerByte(high);
    Reg::Add(counts, low, high, all);
    Reg::ShiftRights(word, counts, int16_t{8}, all);
    Reg::Add(counts, counts, word, all);
    Reg::ShiftRights(word, counts, int16_t{16}, all);
    Reg::Add(counts, counts, word, all);
    Reg::Duplicate(word, 255U);
    Reg::And(counts, counts, word, all);
    return firstMatch;
}

__simd_callee__ inline void MatchExpertIds(RouteBits& counts, Reg::MaskReg& firstMatch, RouteBits& keys,
                                           Reg::MaskReg& valid, uint32_t experts)
{
    RouteBits one, zero, ones, weight, lowWeight, highWeight, low, high, bitMask, flip, part;
    Reg::RegTensor<int32_t> index, last;
    Reg::MaskReg set;
    auto all = Reg::CreateMask<uint32_t>();
    uint32_t halfWidth = 32;
    auto lower = Reg::UpdateMask<uint32_t>(halfWidth);
    Reg::Duplicate(one, 1U);
    Reg::Duplicate(zero, 0U);
    Reg::Duplicate(ones, UINT32_MAX);
    Reg::Arange(index, 0);
    Reg::Duplicate(last, 31);
    Reg::And(index, index, last, all);
    Reg::ShiftLeft(weight, one, index, all);
    Reg::Select(lowWeight, weight, zero, lower);
    Reg::Select(highWeight, zero, weight, lower);
    GetRouteMask(low, lowWeight, valid);
    GetRouteMask(high, highWeight, valid);
    // 逐位比较专家编号。低、高两个 32 位掩码合起来标出 64 个位置中编号相同的项。
    for (uint32_t bit = 1; bit < experts; bit <<= 1) {
        Reg::Duplicate(part, bit);
        Reg::And(part, keys, part, all);
        Reg::Compares<uint32_t, CMPMODE::NE>(set, part, 0U, valid);
        Reg::Select(flip, zero, ones, set);
        GetRouteMask(bitMask, lowWeight, set);
        Reg::Xor(bitMask, bitMask, flip, all);
        Reg::And(low, low, bitMask, all);
        GetRouteMask(bitMask, highWeight, set);
        Reg::Xor(bitMask, bitMask, flip, all);
        Reg::And(high, high, bitMask, all);
    }
    firstMatch = CalSameExpertCnt(counts, low, high, weight, valid);
}

__simd_vf__ __aicore__ inline void CalExpertCntByTile(__ubuf__ int32_t* row, __ubuf__ int32_t* ids, uint32_t routes,
                                                      uint32_t experts, uint32_t flatBase)
{
    Reg::RegTensor<int32_t> columns, lanes, counts, current;
    RouteBits offsets;
    Reg::MaskReg usable, owned;
    const uint32_t available = UINT32_MAX - flatBase;
    const int32_t limit = static_cast<int32_t>(available < routes ? available : routes);
    for (uint32_t end = routes; end > 0;) {
        const uint32_t base = (end - 1) / COUNT_LANES * COUNT_LANES;
        uint32_t count = end - base;
        auto valid = Reg::UpdateMask<int32_t>(count);
        Reg::LoadAlign(columns, ids + base);
        Reg::Arange(lanes, static_cast<int32_t>(base));
        auto& keys = reinterpret_cast<RouteBits&>(columns);
        Reg::Compares<uint32_t, CMPMODE::LT>(usable, keys, experts, valid);
        MatchExpertIds(reinterpret_cast<RouteBits&>(counts), owned, keys, usable, experts);
        Reg::Muls(offsets, keys, 2U, owned);
        Reg::Gather(current, row, offsets, owned);
        Reg::Add(counts, counts, current, owned);
        Reg::Mins(lanes, lanes, limit, owned);
        auto& positions = reinterpret_cast<RouteBits&>(lanes);
        Reg::Adds(positions, positions, flatBase, owned);
        Reg::LocalMemBar<Reg::MemType::VEC_LOAD, Reg::MemType::VEC_STORE>();
        Reg::Scatter(row, counts, offsets, owned);
        Reg::Scatter(row + 1, lanes, offsets, owned);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_STORE>();
        end = base;
    }
}

template <uint32_t Stride = 1>
__simd_callee__ inline void InclusiveScan(Reg::RegTensor<int32_t>& value)
{
    auto allMask = Reg::CreateMask<int32_t>();
    Reg::RegTensor<int32_t> lane, index, previous, zero;
    Reg::Arange(lane, 0);
    Reg::Duplicate(zero, 0);
#pragma unroll
    for (uint32_t step = Stride; step < COUNT_LANES; step *= 2) {
        Reg::MaskReg valid;
        Reg::Adds(index, lane, -static_cast<int32_t>(step), allMask);
        Reg::Compares<int32_t, CMPMODE::GE>(valid, index, 0, allMask);
        Reg::Maxs(index, index, 0, allMask);
        Reg::Gather(previous, value, reinterpret_cast<RouteBits&>(index));
        Reg::Select(previous, previous, zero, valid);
        Reg::Add(value, value, previous, allMask);
    }
}

__simd_vf__ __aicore__ inline void AccumulateCountLines(__ubuf__ int32_t* lines, __ubuf__ int32_t* carryWords,
                                                        uint32_t rows, bool firstTile)
{
    constexpr int32_t columnsPerLine = 64 / sizeof(uint64_t);
    Reg::RegTensor<int32_t> lane, zero, carry, value, high;
    Reg::RegTensor<uint32_t> columns, columnMask, carryOffsets, wordOffsets, lastRow;
    auto all = Reg::CreateMask<int32_t>();
    Reg::Arange(lane, 0);
    Reg::Duplicate(zero, 0, all);
    Reg::Duplicate(columnMask, static_cast<uint32_t>(columnsPerLine - 1), all);
    Reg::And(columns, reinterpret_cast<RouteBits&>(lane), columnMask, all);
    Reg::Muls(carryOffsets, columns, 2U, all);
    Reg::Muls(wordOffsets, reinterpret_cast<RouteBits&>(lane), 2U, all);
    Reg::Adds(lastRow, columns, COUNT_LANES - columnsPerLine, all);
    Reg::Move(carry, zero);
    if (!firstTile) {
        Reg::Gather(carry, carryWords, carryOffsets, all);
    }
    const uint32_t payloadWords = rows * columnsPerLine;
    uint32_t remaining = payloadWords;
    for (uint32_t base = 0; base < payloadWords; base += COUNT_LANES) {
        const bool full = payloadWords - base >= COUNT_LANES;
        auto valid = Reg::UpdateMask<int32_t>(remaining);
        if (full) {
            Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_DINTLV_B32>(value, high, lines + 2 * base);
        } else {
            Reg::Gather(value, lines + 2 * base, wordOffsets, valid);
            Reg::Select(value, value, zero, valid);
        }
        InclusiveScan<columnsPerLine>(value);
        Reg::Add(value, value, carry, all);
        if (full) {
            Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_INTLV_B32>(lines + 2 * base, value, high, all);
        } else {
            Reg::Scatter(lines + 2 * base, value, wordOffsets, valid);
        }
        Reg::Gather(carry, value, lastRow);
    }
    uint32_t carryCount = columnsPerLine;
    auto carryMask = Reg::UpdateMask<int32_t>(carryCount);
    Reg::Scatter(carryWords, carry, carryOffsets, carryMask);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ __aicore__ inline void BuildCountPrefixes(__ubuf__ int32_t* rankRows, __ubuf__ int32_t* prefixes,
                                                      uint32_t ranks, uint32_t experts, int32_t previous)
{
    // 每块前缀最多 256 项，rank 数在 [1, 256] 内。
    // 此时用 ceil(2^16 / ranks) 乘以块内下标再右移 16 位，可精确得到专家下标。
    const uint32_t rowWords = (experts + 7U) / 8U * 8U;
    const int32_t reciprocal = static_cast<int32_t>((65536U + ranks - 1U) / ranks);
    Reg::RegTensor<int32_t> lane, index, expert, rank, offsets, zero, counts, scan, carry, sum;
    auto all = Reg::CreateMask<int32_t>();
    Reg::Arange(lane, 0);
    Reg::Duplicate(zero, 0, all);
    Reg::Duplicate(carry, previous, all);
    uint32_t remaining = experts * ranks;
    for (uint32_t base = 0; base < experts * ranks; base += COUNT_LANES) {
        auto valid = Reg::UpdateMask<int32_t>(remaining);
        Reg::Adds(index, lane, static_cast<int32_t>(base), all);
        Reg::Muls(expert, index, reciprocal, all);
        Reg::ShiftRights(expert, expert, static_cast<int16_t>(16), all);
        Reg::Muls(rank, expert, static_cast<int32_t>(ranks), all);
        Reg::Sub(rank, index, rank, all);
        Reg::Muls(offsets, rank, static_cast<int32_t>(rowWords), all);
        Reg::Add(offsets, offsets, expert, all);
        Reg::Gather(counts, rankRows, reinterpret_cast<RouteBits&>(offsets), valid);
        Reg::Select(counts, counts, zero, valid);
        Reg::Move(scan, counts);
        InclusiveScan(scan);
        Reg::Add(scan, scan, carry, all);
        Reg::StoreAlign(prefixes + base, scan, valid);
        Reg::Reduce<Reg::ReduceType::SUM>(sum, counts, valid);
        Reg::Duplicate(sum, sum, all);
        Reg::Add(carry, carry, sum, all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <bool Cumulative>
__simd_vf__ __aicore__ inline void BuildExpertCounts(__ubuf__ int32_t* prefixes, __ubuf__ int32_t* expertCounts,
                                                     uint32_t ranks, uint32_t experts, int32_t previous)
{
    Reg::RegTensor<int32_t> lane, index, offsets, total, prior, priorOffset, zero, initial;
    auto all = Reg::CreateMask<int32_t>();
    Reg::Arange(lane, 0);
    Reg::Duplicate(zero, 0, all);
    Reg::Duplicate(initial, previous, all);
    uint32_t remaining = experts;
    for (uint32_t base = 0; base < experts; base += COUNT_LANES) {
        auto valid = Reg::UpdateMask<int32_t>(remaining);
        Reg::Adds(index, lane, static_cast<int32_t>(base), all);
        Reg::Adds(offsets, index, 1, all);
        Reg::Muls(offsets, offsets, static_cast<int32_t>(ranks), all);
        Reg::Adds(offsets, offsets, -1, all);
        Reg::Gather(total, prefixes, reinterpret_cast<RouteBits&>(offsets), valid);
        if constexpr (!Cumulative) {
            Reg::MaskReg hasPrevious;
            Reg::Compares<int32_t, CMPMODE::GT>(hasPrevious, index, 0, valid);
            Reg::Adds(priorOffset, offsets, -static_cast<int32_t>(ranks), all);
            Reg::Maxs(priorOffset, priorOffset, 0, all);
            Reg::Gather(prior, prefixes, reinterpret_cast<RouteBits&>(priorOffset), hasPrevious);
            Reg::Select(prior, prior, initial, hasPrevious);
            Reg::Sub(total, total, prior, valid);
        }
        Reg::Muls(index, index, 2, all);
        auto& dst = reinterpret_cast<RouteBits&>(index);
        Reg::Scatter(expertCounts, total, dst, valid);
        Reg::Scatter(expertCounts + 1, zero, dst, valid);
    }
}

// 对行数或前缀差求和。汇总填槽进度时，只计入批号匹配的行。
template <bool CheckBatchId = false, bool PrefixDifference = false>
__simd_vf__ __aicore__ inline void SumRows(__ubuf__ int32_t* source, __ubuf__ int32_t* result, uint32_t entries,
                                           uint32_t stride = 1, uint64_t batchId = 0)
{
    Reg::RegTensor<int32_t> rows, low, high, zero, values, sum, total;
    Reg::RegTensor<uint32_t> offsets;
    auto all = Reg::CreateMask<int32_t>();
    auto first = Reg::CreateMask<int32_t, Reg::MaskPattern::VL1>();
    Reg::Duplicate(total, 0, all);
    Reg::Duplicate(zero, 0, all);
    uint32_t remaining = entries;
    for (uint32_t base = 0; base < entries; base += COUNT_LANES) {
        auto valid = Reg::UpdateMask<int32_t>(remaining);
        if constexpr (CheckBatchId || PrefixDifference) {
            Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(offsets), 0);
            Reg::Adds(offsets, offsets, base + (CheckBatchId ? 2U : 0U), valid);
            Reg::Muls(offsets, offsets, stride, valid);
            Reg::Gather(rows, source, offsets, valid);
            if constexpr (CheckBatchId) {
                Reg::Gather(low, source + 2, offsets, valid);
                Reg::Gather(high, source + 3, offsets, valid);
                Reg::MaskReg lowMatch, highMatch, match;
                Reg::CompareScalar<int32_t, CMPMODE::EQ>(lowMatch, low, static_cast<int32_t>(batchId), valid);
                Reg::CompareScalar<int32_t, CMPMODE::EQ>(highMatch, high, static_cast<int32_t>(batchId >> 32U), valid);
                Reg::And(match, lowMatch, highMatch, valid);
                Reg::Select(values, rows, zero, match);
            } else {
                Reg::Gather(high, source + 1, offsets, valid);
                Reg::Sub(values, high, rows, valid);
            }
        } else {
            Reg::LoadAlign(values, source + base);
        }
        Reg::Reduce<Reg::ReduceType::SUM>(sum, values, valid);
        Reg::Add(total, total, sum, first);
    }
    Reg::StoreAlign(result, total, first);
}

__simd_vf__ __aicore__ inline void CalSendCntPrefix(__ubuf__ int32_t* totals, __ubuf__ int32_t* begins,
                                                    uint32_t experts, uint32_t sharedRanks, uint32_t localExperts)
{
    Reg::RegTensor<int32_t> index, counts, scan, zero, carry, sum;
    auto all = Reg::CreateMask<int32_t>();
    Reg::Duplicate(zero, 0, all);
    // 按目的卡分别累加前缀，避免所有卡的总行数超出单卡计数范围。
    for (uint32_t first = 0; first < experts;) {
        const uint32_t count = first < sharedRanks ? 1 : localExperts;
        uint32_t remaining = count;
        Reg::Duplicate(carry, 0, all);
        for (uint32_t base = 0; base < count; base += COUNT_LANES) {
            auto valid = Reg::UpdateMask<int32_t>(remaining);
            Reg::Arange(index, static_cast<int32_t>(first + base));
            Reg::Muls(index, index, 2, valid);
            auto& offsets = reinterpret_cast<RouteBits&>(index);
            Reg::Gather(counts, totals, offsets, valid);
            Reg::Select(counts, counts, zero, valid);
            Reg::Move(scan, counts);
            InclusiveScan(scan);
            Reg::Add(scan, scan, carry, all);
            Reg::Scatter(begins + 1, scan, offsets, valid);
            Reg::Reduce<Reg::ReduceType::SUM>(sum, counts, valid);
            Reg::Duplicate(sum, sum, all);
            Reg::Add(carry, carry, sum, all);
        }
        first += count;
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ __aicore__ inline void MaskExpertIds(__ubuf__ int32_t* ids, __ubuf__ int8_t* mask, uint32_t routes)
{
    Reg::RegTensor<int32_t> values, invalid;
    Reg::RegTensor<int8_t> flags;
    Reg::MaskReg on, active;
    auto all = Reg::CreateMask<int32_t>();
    auto bytes = Reg::CreateMask<int8_t>();
    Reg::Duplicate(invalid, -1, all);
    for (uint32_t i = 0; i < routes; i += COUNT_LANES) {
        Reg::LoadAlign(flags, mask + i);
        Reg::CompareScalar<int8_t, CMPMODE::EQ>(on, flags, int8_t{1}, bytes);
        UnpackMask32<int8_t>(active, on);
        Reg::LoadAlign(values, ids + i);
        Reg::Select(values, values, invalid, active);
        Reg::StoreAlign(ids + i, values, all);
    }
}

// 只保留当前专家有 token 的统计核。每个核的 4 列计数占 32 字节。
__simd_vf__ __aicore__ inline void SelectSourceCores(__ubuf__ int32_t* totals, __ubuf__ int32_t* output, uint32_t cores,
                                                     int32_t carry, int32_t begin)
{
    Reg::RegTensor<int32_t> lane, offsets, limit, index, previous, initial, compact;
    auto all = Reg::CreateMask<int32_t>();
    auto valid = Reg::UpdateMask<int32_t>(cores);
    auto first = Reg::CreateMask<int32_t, Reg::MaskPattern::VL1>();
    Reg::Arange(lane, 0);
    Reg::Muls(offsets, lane, 8, all);
    Reg::Gather(limit, totals, reinterpret_cast<Reg::RegTensor<uint32_t>&>(offsets), valid);
    Reg::Adds(index, lane, -1, all);
    Reg::Maxs(index, index, 0, all);
    Reg::Gather(previous, limit, reinterpret_cast<Reg::RegTensor<uint32_t>&>(index));
    Reg::Duplicate(initial, carry, all);
    Reg::Select(previous, initial, previous, first);
    Reg::Maxs(previous, previous, begin, valid);
    Reg::MaskReg active;
    Reg::Compare<int32_t, CMPMODE::GT>(active, limit, previous, valid);
    Reg::UnalignRegForStore cache;
    Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    Reg::GatherMask<int32_t, Reg::GatherMaskMode::STORE_REG>(compact, lane, active);
    Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(output, compact, cache);
    Reg::StoreUnAlignPost(output, cache);
}

// 将有效行的卡号、token 下标和 topk 下标排成连续的三元组。
__simd_vf__ __aicore__ inline void FillTriple(__ubuf__ int32_t* records, uint32_t rows, uint32_t rank)
{
    Reg::RegTensor<int32_t> lane, offsets, tokens, positions, source;
    auto valid = Reg::UpdateMask<int32_t>(rows);
    Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_DINTLV_B32>(tokens, positions, records);
    Reg::Arange(lane, 0);
    Reg::Muls(offsets, lane, 3, valid);
    Reg::Duplicate(source, static_cast<int32_t>(rank), valid);
    auto& out = reinterpret_cast<RouteBits&>(offsets);
    auto* dst = records + 2 * COUNT_LANES;
    Reg::Scatter(dst, source, out, valid);
    Reg::Scatter(dst + 1, tokens, out, valid);
    Reg::Scatter(dst + 2, positions, out, valid);
}
} // namespace MoeDistributeDispatchV2A5UrmaImpl
#endif // MOE_DISTRIBUTE_DISPATCH_V2_A5_URMA_ROUTE_H
