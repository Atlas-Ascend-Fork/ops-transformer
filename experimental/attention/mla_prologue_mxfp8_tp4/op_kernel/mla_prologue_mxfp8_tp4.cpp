#define DSV4_MLA_SUPPRESS_DIRECT_SUBMISSION_ENTRY 1
#include "mla_prologue_mxfp8_tp4_tiling.h"
#include "mx_prologue_v1_kernel.h"

// Shared device body for the versioned integration entry and the symbol that
// msOpGen derives from the OpType.  Keeping the body in one function prevents
// the registry-compatible alias from drifting from the exported 0903 kernel.
__aicore__ inline void mla_prologue_mxfp8_tp4_0903_impl(GM_ADDR x, GM_ADDR wqa, GM_ADDR wqaScale, GM_ADDR wkv,
                                                        GM_ADDR wkvScale, GM_ADDR wqb, GM_ADDR wqbScale, GM_ADDR qGamma,
                                                        GM_ADDR qbGamma, GM_ADDR kvGamma, GM_ADDR cos, GM_ADDR sin,
                                                        GM_ADDR slotMapping, GM_ADDR kvCache, GM_ADDR q, GM_ADDR qr,
                                                        GM_ADDR qrScale, GM_ADDR kvCacheOut, GM_ADDR userWorkspace,
                                                        uint32_t m, uint32_t tp)
{
    // kvCache is intentionally passed as an input for graph dependency and
    // kvCacheOut must alias it.  The kernel writes only the selected rows.
    (void)kvCache;
    Dsv4Mla950::MxGeneric::Dispatch(m, tp, x, wqa, wqaScale, wkv, wkvScale, wqb, wqbScale, qGamma, qbGamma, kvGamma,
                                    cos, sin, slotMapping, q, qr, qrScale, kvCacheOut, userWorkspace);
}

#define DSV4_MLA_PROLOGUE_MXFP8_TP4_ENTRY(entryName) \
    extern "C" __global__ __aicore__ void entryName( \
        GM_ADDR x, GM_ADDR wqa, GM_ADDR wqaScale, GM_ADDR wkv, GM_ADDR wkvScale, GM_ADDR wqb, GM_ADDR wqbScale, \
        GM_ADDR qGamma, GM_ADDR qbGamma, GM_ADDR kvGamma, GM_ADDR cos, GM_ADDR sin, GM_ADDR slotMapping, \
        GM_ADDR kvCache, GM_ADDR q, GM_ADDR qr, GM_ADDR qrScale, GM_ADDR kvCacheOut, GM_ADDR workspace, \
        GM_ADDR tiling) \
    { \
        REGISTER_TILING_DEFAULT(optiling::MlaPrologueMxfp8Tp4TilingData); \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2); \
        const __gm__ dsv4_mla_contract::RawTilingData* rawTiling = \
            reinterpret_cast<const __gm__ dsv4_mla_contract::RawTilingData*>(tiling); \
        GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace); \
        if (userWorkspace == nullptr) { \
            return; \
        } \
        mla_prologue_mxfp8_tp4_0903_impl(x, wqa, wqaScale, wkv, wkvScale, wqb, wqbScale, qGamma, qbGamma, kvGamma, \
                                         cos, sin, slotMapping, kvCache, q, qr, qrScale, kvCacheOut, userWorkspace, \
                                         rawTiling->m, rawTiling->tp); \
    }

// Public versioned kernel entry requested by the model integration.
DSV4_MLA_PROLOGUE_MXFP8_TP4_ENTRY(mla_prologue_mxfp8_tp4_0903)

// Standard custom-op builders derive this symbol from MlaPrologueMxfp8Tp4.
// It is an ABI alias with the exact same device body, not a second algorithm.
DSV4_MLA_PROLOGUE_MXFP8_TP4_ENTRY(mla_prologue_mxfp8_tp4)

#undef DSV4_MLA_PROLOGUE_MXFP8_TP4_ENTRY
