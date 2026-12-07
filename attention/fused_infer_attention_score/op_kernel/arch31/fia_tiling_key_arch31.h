/* *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fia_tiling_key_arch31.h
 * \brief arch31 (KirinX90 / Kirin9030) Tiling Key 唯一真源（host / kernel 共用）
 *
 * 设计原则：Tiling Key 只编码会改变编译产物的模板参数，运行期参数
 * （是否有 tensor mask / seqLen 等）一律放在 tilingData 中。
 *
 * 编码（prefix 6000000000000000000ULL 的低 19 bit 为 0，可安全叠加）：
 *   [3:0]   layout   0=BNSD 1=BSH 2=BSND
 *   [7:4]   path     0=legacy 1=hp_prefill 2=hp_decode
 *   [11:8]  dTier    reserved（HP 头维改为运行期，当前恒为 0）
 *   [15:12] dtype    0=fp16（预留 bf16/fp8/fullquant）
 *
 * 注意：CANN 预编译阶段会扫描 TILING_KEY_IS，要求参数是数字字面量或宏，
 * 因此 key 必须用 #define 暴露（不能用 constexpr 变量）。数值与语义的
 * 一致性由下面的 static_assert 保证。
 */
#ifndef FIA_TILING_KEY_ARCH31_H
#define FIA_TILING_KEY_ARCH31_H

#include <cstdint>

enum class FIA_LAYOUT_ARCH31 : uint32_t {
    BNSD = 0,
    BSH = 1,
    BSND = 2,
    NZ = 4,
};

enum FiaArch31Path : uint32_t {
    ARCH31_PATH_LEGACY = 0,
    ARCH31_PATH_HP_PREFILL = 1,
    ARCH31_PATH_HP_DECODE = 2,
};

enum FiaArch31HeadDimTier : uint32_t {
    ARCH31_DTIER_DYNAMIC = 0,
    ARCH31_DTIER_256 = 1,
    ARCH31_DTIER_512 = 2,
};

enum FiaArch31Dtype : uint32_t {
    ARCH31_DTYPE_FP16 = 0,
};

constexpr uint64_t FIA_ARCH31_KEY_BASE = 6000000000000000000ULL;

// 带宽微基准标记（写入 fdParams.reserved；仅调试用途，正常路径不会出现该值）。
constexpr uint32_t FIA_ARCH31_BW_BENCH_MAGIC = 0xB0u;

constexpr uint64_t FiaArch31Key(uint32_t layout, uint32_t path, uint32_t dTier, uint32_t dtype = ARCH31_DTYPE_FP16)
{
    return FIA_ARCH31_KEY_BASE | (static_cast<uint64_t>(layout) & 0xFULL) |
           ((static_cast<uint64_t>(path) & 0xFULL) << 4) | ((static_cast<uint64_t>(dTier) & 0xFULL) << 8) |
           ((static_cast<uint64_t>(dtype) & 0xFULL) << 12);
}

constexpr uint32_t FiaArch31KeyLayout(uint64_t key)
{
    return static_cast<uint32_t>(key & 0xFULL);
}

constexpr uint32_t FiaArch31KeyPath(uint64_t key)
{
    return static_cast<uint32_t>((key >> 4) & 0xFULL);
}

constexpr uint32_t FiaArch31KeyDTier(uint64_t key)
{
    return static_cast<uint32_t>((key >> 8) & 0xFULL);
}

constexpr uint32_t FiaArch31KeyDtype(uint64_t key)
{
    return static_cast<uint32_t>((key >> 12) & 0xFULL);
}

// ---------------------------------------------------------------------------
// 数值定义（宏：预编译阶段可解析）。5 个 key 与 5 个 kernel 模板实例一一对应：
// 3 个 legacy(layout) + 2 个 HP(prefill/decode，输入限 BNSD，headDim 运行期)。
// ---------------------------------------------------------------------------
#define FIA_ARCH31_KEY_LEGACY_BNSD 6000000000000000000ULL
#define FIA_ARCH31_KEY_LEGACY_BSH 6000000000000000001ULL
#define FIA_ARCH31_KEY_LEGACY_BSND 6000000000000000002ULL
#define FIA_ARCH31_KEY_HP_PREFILL 6000000000000000016ULL
#define FIA_ARCH31_KEY_HP_DECODE 6000000000000000032ULL

// 语义表：name, layout, path, headDimTier
#define FIA_ARCH31_KEY_TABLE(X) \
    X(FIA_ARCH31_KEY_LEGACY_BNSD, 0U, 0U, 0U) \
    X(FIA_ARCH31_KEY_LEGACY_BSH, 1U, 0U, 0U) \
    X(FIA_ARCH31_KEY_LEGACY_BSND, 2U, 0U, 0U) \
    X(FIA_ARCH31_KEY_HP_PREFILL, 0U, 1U, 0U) \
    X(FIA_ARCH31_KEY_HP_DECODE, 0U, 2U, 0U)

#define FIA_ARCH31_KEY_CHECK(name, layout, path, dTier) \
    static_assert((name) == FiaArch31Key(layout, path, dTier), "arch31 tiling key encoding mismatch: " #name);
FIA_ARCH31_KEY_TABLE(FIA_ARCH31_KEY_CHECK)
#undef FIA_ARCH31_KEY_CHECK

constexpr uint64_t FIA_ARCH31_ALL_KEYS[] = {
#define FIA_ARCH31_KEY_ITEM(name, layout, path, dTier) name,
    FIA_ARCH31_KEY_TABLE(FIA_ARCH31_KEY_ITEM)
#undef FIA_ARCH31_KEY_ITEM
};

constexpr uint32_t FIA_ARCH31_KEY_COUNT =
    static_cast<uint32_t>(sizeof(FIA_ARCH31_ALL_KEYS) / sizeof(FIA_ARCH31_ALL_KEYS[0]));

#if defined(__cpp_constexpr) && (__cpp_constexpr >= 201304L)
constexpr bool FiaArch31KeysAreUnique()
{
    for (uint32_t i = 0; i < FIA_ARCH31_KEY_COUNT; ++i) {
        for (uint32_t j = i + 1; j < FIA_ARCH31_KEY_COUNT; ++j) {
            if (FIA_ARCH31_ALL_KEYS[i] == FIA_ARCH31_ALL_KEYS[j]) {
                return false;
            }
        }
    }
    return true;
}
static_assert(FiaArch31KeysAreUnique(), "arch31 tiling keys must be unique");
#endif

#endif // FIA_TILING_KEY_ARCH31_H
