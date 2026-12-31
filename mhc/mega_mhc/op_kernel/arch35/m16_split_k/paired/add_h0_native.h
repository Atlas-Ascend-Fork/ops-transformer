/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include "device.h"
// Keep the VF instruction count in sync with the hand-scheduled Post body.
#define MHC_FRONT32_ADD_H0_256_VF_WORDS "378"
#if defined(TILING_KEY_VAR) && ((TILING_KEY_VAR & 15UL) == 11UL)
#define MHC_POST_VF_ALIGNMENT ".p2align 10\n"
#else
#define MHC_POST_VF_ALIGNMENT ".p2align 9\n"
#endif
asm(R"mhc_vf(
.simd
)mhc_vf" MHC_POST_VF_ALIGNMENT R"mhc_vf(
.type mhc_front32_add_h0_256_vf,@function
mhc_front32_add_h0_256_vf:
PSET.b32 P1, #0
PSET.b16 P2, #0
VLDI V0, [S24], #0, #3, #0
VLDI V1, [S26], #0, #3, #0
VLDI V2, [S26], #1, #3, #0
VLDI V3, [S26], #2, #3, #0
VLDI V4, [S26], #3, #3, #0
VLDI V5, [S2], #-92, #14, #0
SADDI.b32 S68, S24, #4
SMOVI S74, #4
VCVTFF.bf162f32 V5, V5, P2, #0
VLDI V13, [S22], #-64, #0, #0
VLDI V6, [S2], #-88, #14, #0
SADDI.b32 S69, S26, #16
SMOV.b32 S65, S10
VMUL.f32 V5, V5, V0, P1
VCVTFF.bf162f32 V6, V6, P2, #0
VLDI V14, [S22], #-56, #0, #0
VLDI V7, [S2], #-84, #14, #0
SMOVI S71, #10240
SMOV.b32 S64, S2
VMUL.f32 V5, V5, V13, P1
VMUL.f32 V6, V6, V0, P1
VCVTFF.bf162f32 V7, V7, P2, #0
VLDI V13, [S22], #-48, #0, #0
VLDI V8, [S2], #-80, #14, #0
SMOVI S72, #8192
VCVTFF.f322bf16 V5, V5, P1, #0, #0, #1
VMUL.f32 V6, V6, V14, P1
VMUL.f32 V7, V7, V0, P1
VCVTFF.bf162f32 V8, V8, P2, #0
VLDI V14, [S22], #-40, #0, #0
VLDI V9, [S2], #-12, #14, #0
SMOV.b32 S66, S18
VCVTFF.f322bf16 V6, V6, P1, #0, #0, #1
VLDI V15, [S65], #-128, #0, #0
VLDI V16, [S65], #-64, #0, #0
VLDI V17, [S65], #0, #0, #0
VLDI V18, [S65], #64, #0, #0
VMUL.f32 V7, V7, V13, P1
VMUL.f32 V8, V8, V0, P1
VCVTFF.bf162f32 V9, V9, P2, #0
VLDI V13, [S22], #96, #0, #0
VLDI V10, [S2], #-8, #14, #0
SMOV.b32 S67, S20
VCVTFF.f322bf16 V7, V7, P1, #0, #0, #1
VMULA.f32 V15, V5, V1, P1
VLDI V19, [S65], #-120, #0, #0
VMULA.f32 V16, V5, V2, P1
VLDI V20, [S65], #-56, #0, #0
VMULA.f32 V17, V5, V3, P1
VLDI V21, [S65], #8, #0, #0
VMULA.f32 V18, V5, V4, P1
VLDI V22, [S65], #72, #0, #0
VMUL.f32 V8, V8, V14, P1
VMUL.f32 V9, V9, V0, P1
VCVTFF.bf162f32 V10, V10, P2, #0
VLDI V14, [S22], #104, #0, #0
VLDI V11, [S2], #-4, #14, #0
SMOVI S73, #2048
SMOVI S70, #3
VCVTFF.f322bf16 V8, V8, P1, #0, #0, #1
VMULA.f32 V19, V6, V1, P1
VCVTFF.f322bf16 V15, V15, P1, #0, #0, #0
VLDI V23, [S65], #-112, #0, #0
VMULA.f32 V20, V6, V2, P1
VCVTFF.f322bf16 V16, V16, P1, #0, #0, #0
VLDI V24, [S65], #-48, #0, #0
VMULA.f32 V21, V6, V3, P1
VCVTFF.f322bf16 V17, V17, P1, #0, #0, #0
VLDI V25, [S65], #16, #0, #0
VMULA.f32 V22, V6, V4, P1
VCVTFF.f322bf16 V18, V18, P1, #0, #0, #0
VLDI V26, [S65], #80, #0, #0
VMUL.f32 V9, V9, V13, P1
VMUL.f32 V10, V10, V0, P1
VCVTFF.bf162f32 V11, V11, P2, #0
VLDI V13, [S22], #112, #0, #0
VLDS V12, [S64], S71, #14, #1
VLOOPV2_V310 S70, #182, #1, #0
VCVTFF.f322bf16 V9, V9, P1, #0, #0, #1
VMULA.f32 V23, V7, V1, P1
VCVTFF.f322bf16 V19, V19, P1, #0, #0, #0
VSTI V15, [S66], #-60, #7, P1, #0
VLDI V27, [S65], #-104, #0, #0
VMULA.f32 V24, V7, V2, P1
VCVTFF.f322bf16 V20, V20, P1, #0, #0, #0
VSTI V16, [S66], #-44, #7, P1, #0
VLDI V28, [S65], #-40, #0, #0
VMULA.f32 V25, V7, V3, P1
VCVTFF.f322bf16 V21, V21, P1, #0, #0, #0
VSTI V17, [S66], #-28, #7, P1, #0
VLDI V29, [S65], #24, #0, #0
VMULA.f32 V26, V7, V4, P1
VCVTFF.f322bf16 V22, V22, P1, #0, #0, #0
VSTI V18, [S66], #-12, #7, P1, #0
VLDI V30, [S65], #88, #0, #0
VMUL.f32 V10, V10, V14, P1
VMUL.f32 V11, V11, V0, P1
VCVTFF.bf162f32 V12, V12, P2, #0
VLDI V14, [S22], #120, #0, #0
VLDI V5, [S64], #-92, #14, #0
VCVTFF.f322bf16 V10, V10, P1, #0, #0, #1
VMULA.f32 V27, V8, V1, P1
VCVTFF.f322bf16 V23, V23, P1, #0, #0, #0
VSTI V19, [S66], #-56, #7, P1, #0
VLDI V15, [S65], #-96, #0, #0
VMULA.f32 V28, V8, V2, P1
VCVTFF.f322bf16 V24, V24, P1, #0, #0, #0
VSTI V20, [S66], #-40, #7, P1, #0
VLDI V16, [S65], #-32, #0, #0
VMULA.f32 V29, V8, V3, P1
VCVTFF.f322bf16 V25, V25, P1, #0, #0, #0
VSTI V21, [S66], #-24, #7, P1, #0
VLDI V17, [S65], #32, #0, #0
VMULA.f32 V30, V8, V4, P1
VCVTFF.f322bf16 V26, V26, P1, #0, #0, #0
VSTI V22, [S66], #-8, #7, P1, #0
VLDI V18, [S65], #96, #0, #0
VMUL.f32 V11, V11, V13, P1
VMUL.f32 V12, V12, V0, P1
VLDS V0, [S68], S74, #3, #1
VCVTFF.bf162f32 V5, V5, P2, #0
VLDI V13, [S22], #-64, #0, #0
VLDI V6, [S64], #-88, #14, #0
VCVTFF.f322bf16 V11, V11, P1, #0, #0, #1
VMULA.f32 V15, V9, V1, P1
VCVTFF.f322bf16 V27, V27, P1, #0, #0, #0
VSTI V23, [S66], #-52, #7, P1, #0
VLDI V19, [S65], #-88, #0, #0
VMULA.f32 V16, V9, V2, P1
VCVTFF.f322bf16 V28, V28, P1, #0, #0, #0
VSTI V24, [S66], #-36, #7, P1, #0
VLDI V20, [S65], #-24, #0, #0
VMULA.f32 V17, V9, V3, P1
VCVTFF.f322bf16 V29, V29, P1, #0, #0, #0
VSTI V25, [S66], #-20, #7, P1, #0
VLDI V21, [S65], #40, #0, #0
VMULA.f32 V18, V9, V4, P1
VCVTFF.f322bf16 V30, V30, P1, #0, #0, #0
VSTI V26, [S66], #-4, #7, P1, #0
VLDI V22, [S65], #104, #0, #0
VMUL.f32 V12, V12, V14, P1
VMUL.f32 V5, V5, V0, P1
VCVTFF.bf162f32 V6, V6, P2, #0
VLDI V14, [S22], #-56, #0, #0
VLDI V7, [S64], #-84, #14, #0
VCVTFF.f322bf16 V12, V12, P1, #0, #0, #1
VMULA.f32 V19, V10, V1, P1
VCVTFF.f322bf16 V15, V15, P1, #0, #0, #0
VSTI V27, [S66], #-48, #7, P1, #0
VLDI V23, [S65], #-80, #0, #0
VMULA.f32 V20, V10, V2, P1
VCVTFF.f322bf16 V16, V16, P1, #0, #0, #0
VSTI V28, [S66], #-32, #7, P1, #0
VLDI V24, [S65], #-16, #0, #0
VMULA.f32 V21, V10, V3, P1
VCVTFF.f322bf16 V17, V17, P1, #0, #0, #0
VSTI V29, [S66], #-16, #7, P1, #0
VLDI V25, [S65], #48, #0, #0
VMULA.f32 V22, V10, V4, P1
VCVTFF.f322bf16 V18, V18, P1, #0, #0, #0
VSTS V30, [S66], S73, #7, P1, #1
VLDI V26, [S65], #112, #0, #0
VMUL.f32 V5, V5, V13, P1
VMUL.f32 V6, V6, V0, P1
VCVTFF.bf162f32 V7, V7, P2, #0
VLDI V13, [S22], #-48, #0, #0
VLDI V8, [S64], #-80, #14, #0
VCVTFF.f322bf16 V5, V5, P1, #0, #0, #1
VMULA.f32 V23, V11, V1, P1
VCVTFF.f322bf16 V19, V19, P1, #0, #0, #0
VSTI V15, [S67], #-60, #7, P1, #0
VLDI V27, [S65], #-72, #0, #0
VMULA.f32 V24, V11, V2, P1
VCVTFF.f322bf16 V20, V20, P1, #0, #0, #0
VSTI V16, [S67], #-44, #7, P1, #0
VLDI V28, [S65], #-8, #0, #0
VMULA.f32 V25, V11, V3, P1
VCVTFF.f322bf16 V21, V21, P1, #0, #0, #0
VSTI V17, [S67], #-28, #7, P1, #0
VLDI V29, [S65], #56, #0, #0
VMULA.f32 V26, V11, V4, P1
VCVTFF.f322bf16 V22, V22, P1, #0, #0, #0
VSTI V18, [S67], #-12, #7, P1, #0
VLDI V30, [S65], #120, #0, #0
SADD.b32 S65, S65, S72
VMUL.f32 V6, V6, V14, P1
VMUL.f32 V7, V7, V0, P1
VCVTFF.bf162f32 V8, V8, P2, #0
VLDI V14, [S22], #-40, #0, #0
VLDI V9, [S64], #-12, #14, #0
VCVTFF.f322bf16 V6, V6, P1, #0, #0, #1
VMULA.f32 V27, V12, V1, P1
VCVTFF.f322bf16 V23, V23, P1, #0, #0, #0
VSTI V19, [S67], #-56, #7, P1, #0
VLDI V15, [S65], #-128, #0, #0
VMULA.f32 V28, V12, V2, P1
VCVTFF.f322bf16 V24, V24, P1, #0, #0, #0
VSTI V20, [S67], #-40, #7, P1, #0
VLDI V16, [S65], #-64, #0, #0
VMULA.f32 V29, V12, V3, P1
VCVTFF.f322bf16 V25, V25, P1, #0, #0, #0
VSTI V21, [S67], #-24, #7, P1, #0
VLDI V17, [S65], #0, #0, #0
VMULA.f32 V30, V12, V4, P1
VCVTFF.f322bf16 V26, V26, P1, #0, #0, #0
VSTI V22, [S67], #-8, #7, P1, #0
VLDI V18, [S65], #64, #0, #0
VLDS V1, [S69], S74, #3, #1
VLDS V2, [S69], S74, #3, #1
VLDS V3, [S69], S74, #3, #1
VLDS V4, [S69], S74, #3, #1
VMUL.f32 V7, V7, V13, P1
VMUL.f32 V8, V8, V0, P1
VCVTFF.bf162f32 V9, V9, P2, #0
VLDI V13, [S22], #96, #0, #0
VLDI V10, [S64], #-8, #14, #0
VCVTFF.f322bf16 V7, V7, P1, #0, #0, #1
VMULA.f32 V15, V5, V1, P1
VCVTFF.f322bf16 V27, V27, P1, #0, #0, #0
VSTI V23, [S67], #-52, #7, P1, #0
VLDI V19, [S65], #-120, #0, #0
VMULA.f32 V16, V5, V2, P1
VCVTFF.f322bf16 V28, V28, P1, #0, #0, #0
VSTI V24, [S67], #-36, #7, P1, #0
VLDI V20, [S65], #-56, #0, #0
VMULA.f32 V17, V5, V3, P1
VCVTFF.f322bf16 V29, V29, P1, #0, #0, #0
VSTI V25, [S67], #-20, #7, P1, #0
VLDI V21, [S65], #8, #0, #0
VMULA.f32 V18, V5, V4, P1
VCVTFF.f322bf16 V30, V30, P1, #0, #0, #0
VSTI V26, [S67], #-4, #7, P1, #0
VLDI V22, [S65], #72, #0, #0
VMUL.f32 V8, V8, V14, P1
VMUL.f32 V9, V9, V0, P1
VCVTFF.bf162f32 V10, V10, P2, #0
VLDI V14, [S22], #104, #0, #0
VLDI V11, [S64], #-4, #14, #0
VCVTFF.f322bf16 V8, V8, P1, #0, #0, #1
VMULA.f32 V19, V6, V1, P1
VCVTFF.f322bf16 V15, V15, P1, #0, #0, #0
VSTI V27, [S67], #-48, #7, P1, #0
VLDI V23, [S65], #-112, #0, #0
VMULA.f32 V20, V6, V2, P1
VCVTFF.f322bf16 V16, V16, P1, #0, #0, #0
VSTI V28, [S67], #-32, #7, P1, #0
VLDI V24, [S65], #-48, #0, #0
VMULA.f32 V21, V6, V3, P1
VCVTFF.f322bf16 V17, V17, P1, #0, #0, #0
VSTI V29, [S67], #-16, #7, P1, #0
VLDI V25, [S65], #16, #0, #0
VMULA.f32 V22, V6, V4, P1
VCVTFF.f322bf16 V18, V18, P1, #0, #0, #0
VSTS V30, [S67], S73, #7, P1, #1
VLDI V26, [S65], #80, #0, #0
VMUL.f32 V9, V9, V13, P1
VMUL.f32 V10, V10, V0, P1
VCVTFF.bf162f32 V11, V11, P2, #0
VLDI V13, [S22], #112, #0, #0
VLDS V12, [S64], S71, #14, #1
VCVTFF.f322bf16 V9, V9, P1, #0, #0, #1
VMULA.f32 V23, V7, V1, P1
VCVTFF.f322bf16 V19, V19, P1, #0, #0, #0
VSTI V15, [S66], #-60, #7, P1, #0
VLDI V27, [S65], #-104, #0, #0
VMULA.f32 V24, V7, V2, P1
VCVTFF.f322bf16 V20, V20, P1, #0, #0, #0
VSTI V16, [S66], #-44, #7, P1, #0
VLDI V28, [S65], #-40, #0, #0
VMULA.f32 V25, V7, V3, P1
VCVTFF.f322bf16 V21, V21, P1, #0, #0, #0
VSTI V17, [S66], #-28, #7, P1, #0
VLDI V29, [S65], #24, #0, #0
VMULA.f32 V26, V7, V4, P1
VCVTFF.f322bf16 V22, V22, P1, #0, #0, #0
VSTI V18, [S66], #-12, #7, P1, #0
VLDI V30, [S65], #88, #0, #0
VMUL.f32 V10, V10, V14, P1
VMUL.f32 V11, V11, V0, P1
VCVTFF.bf162f32 V12, V12, P2, #0
VLDI V14, [S22], #120, #0, #0
VCVTFF.f322bf16 V10, V10, P1, #0, #0, #1
VMULA.f32 V27, V8, V1, P1
VCVTFF.f322bf16 V23, V23, P1, #0, #0, #0
VSTI V19, [S66], #-56, #7, P1, #0
VLDI V15, [S65], #-96, #0, #0
VMULA.f32 V28, V8, V2, P1
VCVTFF.f322bf16 V24, V24, P1, #0, #0, #0
VSTI V20, [S66], #-40, #7, P1, #0
VLDI V16, [S65], #-32, #0, #0
VMULA.f32 V29, V8, V3, P1
VCVTFF.f322bf16 V25, V25, P1, #0, #0, #0
VSTI V21, [S66], #-24, #7, P1, #0
VLDI V17, [S65], #32, #0, #0
VMULA.f32 V30, V8, V4, P1
VCVTFF.f322bf16 V26, V26, P1, #0, #0, #0
VSTI V22, [S66], #-8, #7, P1, #0
VLDI V18, [S65], #96, #0, #0
VMUL.f32 V11, V11, V13, P1
VMUL.f32 V12, V12, V0, P1
VCVTFF.f322bf16 V11, V11, P1, #0, #0, #1
VMULA.f32 V15, V9, V1, P1
VCVTFF.f322bf16 V27, V27, P1, #0, #0, #0
VSTI V23, [S66], #-52, #7, P1, #0
VLDI V19, [S65], #-88, #0, #0
VMULA.f32 V16, V9, V2, P1
VCVTFF.f322bf16 V28, V28, P1, #0, #0, #0
VSTI V24, [S66], #-36, #7, P1, #0
VLDI V20, [S65], #-24, #0, #0
VMULA.f32 V17, V9, V3, P1
VCVTFF.f322bf16 V29, V29, P1, #0, #0, #0
VSTI V25, [S66], #-20, #7, P1, #0
VLDI V21, [S65], #40, #0, #0
VMULA.f32 V18, V9, V4, P1
VCVTFF.f322bf16 V30, V30, P1, #0, #0, #0
VSTI V26, [S66], #-4, #7, P1, #0
VLDI V22, [S65], #104, #0, #0
VMUL.f32 V12, V12, V14, P1
VCVTFF.f322bf16 V12, V12, P1, #0, #0, #1
VMULA.f32 V19, V10, V1, P1
VCVTFF.f322bf16 V15, V15, P1, #0, #0, #0
VSTI V27, [S66], #-48, #7, P1, #0
VLDI V23, [S65], #-80, #0, #0
VMULA.f32 V20, V10, V2, P1
VCVTFF.f322bf16 V16, V16, P1, #0, #0, #0
VSTI V28, [S66], #-32, #7, P1, #0
VLDI V24, [S65], #-16, #0, #0
VMULA.f32 V21, V10, V3, P1
VCVTFF.f322bf16 V17, V17, P1, #0, #0, #0
VSTI V29, [S66], #-16, #7, P1, #0
VLDI V25, [S65], #48, #0, #0
VMULA.f32 V22, V10, V4, P1
VCVTFF.f322bf16 V18, V18, P1, #0, #0, #0
VSTS V30, [S66], S73, #7, P1, #1
VLDI V26, [S65], #112, #0, #0
VMULA.f32 V23, V11, V1, P1
VCVTFF.f322bf16 V19, V19, P1, #0, #0, #0
VSTI V15, [S67], #-60, #7, P1, #0
VLDI V27, [S65], #-72, #0, #0
VMULA.f32 V24, V11, V2, P1
VCVTFF.f322bf16 V20, V20, P1, #0, #0, #0
VSTI V16, [S67], #-44, #7, P1, #0
VLDI V28, [S65], #-8, #0, #0
VMULA.f32 V25, V11, V3, P1
VCVTFF.f322bf16 V21, V21, P1, #0, #0, #0
VSTI V17, [S67], #-28, #7, P1, #0
VLDI V29, [S65], #56, #0, #0
VMULA.f32 V26, V11, V4, P1
VCVTFF.f322bf16 V22, V22, P1, #0, #0, #0
VSTI V18, [S67], #-12, #7, P1, #0
VLDI V30, [S65], #120, #0, #0
VMULA.f32 V27, V12, V1, P1
VCVTFF.f322bf16 V23, V23, P1, #0, #0, #0
VSTI V19, [S67], #-56, #7, P1, #0
VMULA.f32 V28, V12, V2, P1
VCVTFF.f322bf16 V24, V24, P1, #0, #0, #0
VSTI V20, [S67], #-40, #7, P1, #0
VMULA.f32 V29, V12, V3, P1
VCVTFF.f322bf16 V25, V25, P1, #0, #0, #0
VSTI V21, [S67], #-24, #7, P1, #0
VMULA.f32 V30, V12, V4, P1
VCVTFF.f322bf16 V26, V26, P1, #0, #0, #0
VSTI V22, [S67], #-8, #7, P1, #0
VCVTFF.f322bf16 V27, V27, P1, #0, #0, #0
VSTI V23, [S67], #-52, #7, P1, #0
VCVTFF.f322bf16 V28, V28, P1, #0, #0, #0
VSTI V24, [S67], #-36, #7, P1, #0
VCVTFF.f322bf16 V29, V29, P1, #0, #0, #0
VSTI V25, [S67], #-20, #7, P1, #0
VCVTFF.f322bf16 V30, V30, P1, #0, #0, #0
VSTI V26, [S67], #-4, #7, P1, #0
VSTI V27, [S67], #-48, #7, P1, #0
VSTI V28, [S67], #-32, #7, P1, #0
VSTI V29, [S67], #-16, #7, P1, #0
VSTS V30, [S67], S73, #7, P1, #1
SEND
mhc_front32_add_h0_256_vf_end:
.size mhc_front32_add_h0_256_vf,.-mhc_front32_add_h0_256_vf
.a64

.text
.a64
)mhc_vf");
#undef MHC_POST_VF_ALIGNMENT

namespace MegaMhc::Schedule::M16SplitKPaired::front {
MHC_MX_DEVICE uint64_t parameter_pair(uint32_t low, uint32_t high)
{
    constexpr int wordBits = 32;
    return uint64_t(low) | (uint64_t(high) << wordBits);
}

MHC_MX_DEVICE void add_h0(__ubuf__ float* residual, __ubuf__ T* input, __ubuf__ float* gamma, __ubuf__ float* rho,
                          __ubuf__ float* post, __ubuf__ T* output)
{
    const uint32_t h = uint32_t(uint64_t(input)) + 2048;
    const uint32_t g = uint32_t(uint64_t(gamma)) + 2048;
    const uint32_t r = uint32_t(uint64_t(residual));
    const uint32_t out = uint32_t(uint64_t(output));
    uint64_t entry, pc;
    asm volatile("PUSH_PB %2,%3,%4,%5\n"
                 "MOVI %0, mhc_front32_add_h0_256_vf\n"
                 "MOVK %0, mhc_front32_add_h0_256_vf,#1\n"
                 "MOVK %0, mhc_front32_add_h0_256_vf,#2\n"
                 "MOVK %0, mhc_front32_add_h0_256_vf,#3\n"
                 "MOV %1, PC\n"
                 "ADD.s64 %0,%0,%1\n"
                 "VF %0,#" MHC_FRONT32_ADD_H0_256_VF_WORDS "\n"
                 : "=&l"(entry), "=&l"(pc)
                 : "l"(parameter_pair(0x3e22u, h + 896)), "l"(parameter_pair(r + 4096, out + 1920)),
                   "l"(parameter_pair(out + 10112, g)),
                   "l"(parameter_pair(uint32_t(uint64_t(rho)), uint32_t(uint64_t(post))))
                 : "memory");
}
} // namespace MegaMhc::Schedule::M16SplitKPaired::front
#undef MHC_FRONT32_ADD_H0_256_VF_WORDS
