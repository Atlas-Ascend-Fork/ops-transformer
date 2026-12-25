/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSA_SCHEDULE_PROFILE_H
#define GBSA_SCHEDULE_PROFILE_H

#include <cstdint>

namespace GbsaSchedule {

enum class ScheduleArch : int64_t {
    LEGACY = 0, // Default legacy FD schedule.
    ARCH92 = 3, // Ascend 960, legacy FD with up to 64 producers.
};

} // namespace GbsaSchedule

#endif // GBSA_SCHEDULE_PROFILE_H
