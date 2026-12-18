/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License").
 */

#include "aclnnInner_all_reduce_mhc_norm.h"

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"

extern "C" {

aclnnStatus aclnnAllReduceMhcNormGetWorkspaceSize(const aclTensor* commContext, const aclTensor* hOut,
                                                  const aclTensor* residual, const aclTensor* comb,
                                                  const aclTensor* post, const aclTensor* fn, const aclTensor* scale,
                                                  const aclTensor* base, const aclTensor* pre, const aclTensor* weight,
                                                  int64_t worldSize, double normEps, double hcEps, int64_t hcMult,
                                                  int64_t sinkhornIters, aclTensor* reduced, aclTensor* z, aclTensor* y,
                                                  aclTensor* newPost, aclTensor* newComb, aclTensor* newPre,
                                                  aclTensor* norm, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return aclnnInnerAllReduceMhcNormGetWorkspaceSize(commContext, hOut, residual, comb, post, fn, scale, base, pre,
                                                      weight, worldSize, normEps, hcEps, hcMult, sinkhornIters, reduced,
                                                      z, y, newPost, newComb, newPre, norm, workspaceSize, executor);
}

aclnnStatus aclnnAllReduceMhcNorm(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnInnerAllReduceMhcNorm(workspace, workspaceSize, executor, stream);
}
}
