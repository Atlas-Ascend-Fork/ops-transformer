#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host FP32 regression; hardware instructions, synchronization and DMA are mocked."""

from pathlib import Path
import subprocess
import re

import argparse
import tempfile

DEFAULT_SOURCE = (
    Path(__file__).resolve().parents[2]
    / "op_kernel/arch35/text_gated_residual_grad_vector_arch35.h"
)

METHOD_NAMES = (
    "DgammaComp",
    "DgammaAccumAdd",
    "FloatBuf",
    "Pointer",
    "ZeroDgammaAccumulators",
    "TransferDgammaPartial",
    "RestoreDgamma",
    "ReduceDgamma",
)


def method(source, name):
    start = re.search(r"    __aicore__ inline [^\n]*\b" + name + r"\(", source).start()
    pos = start
    opening = source.index("{", pos)
    depth = 1
    end = opening + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    declaration = (
        "    template <bool LOAD>\n" if name == "TransferDgammaPartial" else ""
    )
    return declaration + source[start:end].replace("__aicore__ ", "")


prefix = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <iterator>
#include <vector>
#include "text_gated_residual_grad_constants.h"
using namespace TextGatedResidualGrad;
using GM_ADDR=unsigned char*;
template<class T> struct LocalTensor {T* p; T& operator[](unsigned i)const{return p[i];}};
struct Buffer {std::vector<float> data=std::vector<float>(1024);template<class T> LocalTensor<T> GetWithOffset(unsigned,unsigned off){return {reinterpret_cast<T*>(reinterpret_cast<unsigned char*>(data.data())+off)};}};
void Add(LocalTensor<float>d,LocalTensor<float>a,LocalTensor<float>b,unsigned n){for(unsigned i=0;i<n;i++)d[i]=a[i]+b[i];}
void Sub(LocalTensor<float>d,LocalTensor<float>a,LocalTensor<float>b,unsigned n){for(unsigned i=0;i<n;i++)d[i]=a[i]-b[i];}
void Adds(LocalTensor<float>d,LocalTensor<float>a,float b,unsigned n){for(unsigned i=0;i<n;i++)d[i]=a[i]+b;}
struct GradientScaleTile {
    void operator()(LocalTensor<float> dst, LocalTensor<float> src, float scale, unsigned count) const
    {
        for (unsigned i = 0; i < count; ++i) {
            dst[i] = src[i] * scale;
        }
    }
};
void Duplicate(LocalTensor<float>d,float b,unsigned n){for(unsigned i=0;i<n;i++)d[i]=b;}
struct Kernel {
 Buffer ub_;
 bool kahanDgamma_=true;
 uint32_t dgammaUbOffset_{0};
 static constexpr bool HAS_GAMMA=true;
 unsigned h_=16,bufCount_=16,c_=1,aivNum_=2,aivId_=0,dgammaBytes_=64,ubBufBase_=128;
 struct {uint64_t dgammaPartial=0;} layout_;
 GM_ADDR workspace_=nullptr,gmDgamma_=nullptr;
 template<class T> void CopyIn(GM_ADDR src,uint64_t off,LocalTensor<T> dst,unsigned n){std::memcpy(dst.p,reinterpret_cast<T*>(src)+off,n*sizeof(T));}
 template<class T,bool ATOMIC_ADD=false> void CopyOut(GM_ADDR dst,uint64_t off,LocalTensor<T> src,unsigned n){if constexpr(ATOMIC_ADD){for(unsigned i=0;i<n;i++)reinterpret_cast<T*>(dst)[off+i]+=src[i];}else{std::memcpy(reinterpret_cast<T*>(dst)+off,src.p,n*sizeof(T));}}
"""
suffix = r"""
};
int main(){
 constexpr float scratchSentinel = -19.f;
 constexpr float fp32ExactIntegerLimit = 16777216.f;
 enum Failure { REDUCTION_MISMATCH = 1, RESTORE_MISMATCH, RESIDENT_MISMATCH };
 enum ScratchSlot : unsigned { VALUE, CORRECTED_VALUE, UPDATED_SUM };
 const auto accumulate = [](Kernel& k, float contribution) {
  auto value = k.FloatBuf(VALUE, k.h_);
  auto corrected = k.FloatBuf(CORRECTED_VALUE, k.h_);
  auto updated = k.FloatBuf(UPDATED_SUM, k.h_);
  Duplicate(value, contribution, k.h_);
  k.DgammaAccumAdd(value, k.h_, 0, corrected, updated);
 };
 float partial[64]{},output[16]{};
 for(unsigned core=0;core<2;core++){
  Kernel k;
  accumulate(k, core == 0 ? fp32ExactIntegerLimit : -fp32ExactIntegerLimit);
  if (core == 0) accumulate(k, 1.f);
  std::memcpy(partial+core*32,k.ub_.data.data(),128);
 }
 Kernel reducer;reducer.workspace_=reinterpret_cast<GM_ADDR>(partial);reducer.gmDgamma_=reinterpret_cast<GM_ADDR>(output);reducer.ReduceDgamma();
 std::cout<<output[0]<<'\n';
 for(float v:output)if(v!=1.0f)return REDUCTION_MISMATCH;
 // Model V1/NN taking the whole UB between three successive 5120-row chunks.
 std::memset(partial,0,sizeof(partial));
 Kernel producer;
 producer.workspace_=reinterpret_cast<GM_ADDR>(partial);
 const float contributions[] = {fp32ExactIntegerLimit, 1.f, -fp32ExactIntegerLimit};
 for (unsigned chunk = 0; chunk < std::size(contributions); ++chunk) {
  for(float& word:producer.ub_.data)word=scratchSentinel;
  producer.RestoreDgamma(chunk!=0);
  accumulate(producer, contributions[chunk]);
  producer.TransferDgammaPartial<false>();
 }
 reducer.ReduceDgamma();
 for(float v:output)if(v!=1.f)return RESTORE_MISMATCH;
 // A5 keeps the sum and compensation above V1's scratch while V6 pauses.
 for (float& word : partial) word = 0.f;
 for (float& word : output) word = 0.f;
 Kernel resident;
 resident.workspace_ = reinterpret_cast<GM_ADDR>(partial);
 const auto scratchWords = resident.ub_.data.size() - resident.ubBufBase_ / sizeof(float);
 resident.dgammaUbOffset_ = scratchWords * sizeof(float);
 resident.RestoreDgamma(false);
 for (float contribution : contributions) {
  accumulate(resident, contribution);
  std::fill_n(resident.ub_.data.begin(), scratchWords, scratchSentinel);
  resident.RestoreDgamma(true);
 }
 resident.TransferDgammaPartial<false>();
 reducer.ReduceDgamma();
 for (float v : output) if (v != 1.f) return RESIDENT_MISMATCH;
}
"""
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Execute the actual Kahan methods with host FP32 operations."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help="Compile without running the host regression.",
    )
    args = parser.parse_args()
    source = args.source.read_text()
    methods = []
    for name in METHOD_NAMES:
        methods.append(method(source, name))
    body = "\n".join(methods)
    with tempfile.TemporaryDirectory(prefix="tgrg-kahan-") as tmp:
        cpp = Path(tmp) / "kahan.cpp"
        exe = Path(tmp) / "kahan"
        cpp.write_text(prefix + body + suffix)
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O0",
                "-ffp-contract=off",
                "-I",
                str(DEFAULT_SOURCE.parent.parent),
                str(cpp),
                "-o",
                str(exe),
            ],
            check=True,
        )
        if not args.compile_only:
            subprocess.run([str(exe)], check=True)
    if args.compile_only:
        print("COMPILED: extracted DgammaAccumAdd/ReduceDgamma (not executed)")
    else:
        print("PASS: actual DgammaAccumAdd/ReduceDgamma preserve +1 after cancellation")
