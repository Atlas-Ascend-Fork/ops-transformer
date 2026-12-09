#include "register/op_def_registry.h"

namespace ops {
class MlaPrologueMxfp8Tp4 : public OpDef {
public:
    explicit MlaPrologueMxfp8Tp4(const char* name) : OpDef(name)
    {
#define MLA_INPUT(name_, dtype_, format_)                                  \
        this->Input(name_).ParamType(REQUIRED)                             \
            .DataType({dtype_}).Format({format_})                         \
            .UnknownShapeFormat({format_}).AutoContiguous();
        MLA_INPUT("x", ge::DT_BF16, ge::FORMAT_ND)
        MLA_INPUT("wqa", ge::DT_UINT8, ge::FORMAT_FRACTAL_NZ)
        MLA_INPUT("wqaScale", ge::DT_UINT8, ge::FORMAT_ND)
        MLA_INPUT("wkv", ge::DT_UINT8, ge::FORMAT_FRACTAL_NZ)
        MLA_INPUT("wkvScale", ge::DT_UINT8, ge::FORMAT_ND)
        MLA_INPUT("wqb", ge::DT_UINT8, ge::FORMAT_FRACTAL_NZ)
        MLA_INPUT("wqbScale", ge::DT_UINT8, ge::FORMAT_ND)
        MLA_INPUT("qGamma", ge::DT_BF16, ge::FORMAT_ND)
        MLA_INPUT("qbGamma", ge::DT_BF16, ge::FORMAT_ND)
        MLA_INPUT("kvGamma", ge::DT_BF16, ge::FORMAT_ND)
        MLA_INPUT("cos", ge::DT_FLOAT, ge::FORMAT_ND)
        MLA_INPUT("sin", ge::DT_FLOAT, ge::FORMAT_ND)
        MLA_INPUT("slotMapping", ge::DT_INT32, ge::FORMAT_ND)
        MLA_INPUT("kvCache", ge::DT_UINT8, ge::FORMAT_ND)
#undef MLA_INPUT

#define MLA_OUTPUT(name_, dtype_)                                          \
        this->Output(name_).ParamType(REQUIRED).DataType({dtype_})         \
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        MLA_OUTPUT("q", ge::DT_BF16)
        MLA_OUTPUT("qr", ge::DT_UINT8)
        MLA_OUTPUT("qrScale", ge::DT_UINT8)
        MLA_OUTPUT("kvCacheOut", ge::DT_UINT8)
#undef MLA_OUTPUT

        this->Attr("m").Int();
        this->Attr("tp").Int();

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(false)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(true)
            .PrecisionReduceFlag(false)
            // The op is registered as AiCore; the kernel entry declares the
            // DAV_3510 1-AIC + 2-AIV execution ratio with __mix__(1, 2).
            .ExtendCfgInfo("coreType.value", "AiCore")
            .ExtendCfgInfo("opFile.value", "mla_prologue_mxfp8_tp4");
        this->AICore().AddConfig("ascend950", config);
    }
};

OP_ADD(MlaPrologueMxfp8Tp4);
}  // namespace ops
