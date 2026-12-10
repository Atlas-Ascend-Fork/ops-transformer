#pragma once

// User configuration: extra exponent offset, in integer log2 units.
// Keep this default and cra_config.h aligned, then rebuild the kernel.
// Natural-exp subtraction = CRA_EXP_PRE_SHIFT_BITS * ln(2).
// Examples: 0 -> 0 (original R11); 64 -> 44.3614;
//           80 -> 55.4518; 88 -> 60.9969518893. Default extra offset: 0.
// User configuration: both the extra offset and rho0 log2 offset are zero.
// Larger offsets reduce upper overflow risk but reduce lower dynamic range.
#ifndef CRA_EXP_PRE_SHIFT_BITS
#define CRA_EXP_PRE_SHIFT_BITS 0
#endif

// Derived constants; do not edit these when tuning the offset.
#define CRA_RHO0_LOG2_SHIFT 0
#define CRA_UNIFORM_SHIFT (CRA_RHO0_LOG2_SHIFT + CRA_EXP_PRE_SHIFT_BITS)
#if CRA_EXP_PRE_SHIFT_BITS < 0 || CRA_UNIFORM_SHIFT > 96
#error CRA_EXP_PRE_SHIFT_BITS must be an integer from 0 through 88
#endif
