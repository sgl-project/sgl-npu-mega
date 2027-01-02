#include "common/register_macros.h"
#include "kda_fg_conv_recurrent_onorm/register/op_host/kda_fg_conv_recurrent_onorm_tiling.h"

namespace mk::operators {

SchemaBuilder DefineKdaFgDirectSchema()
{
    auto op = schemaBuilder("kda_fg_conv_recurrent_onorm")
                  .inputs("packed", "aux", "g_b_w", "weight", "norm", "a_log", "bias",
                          "slots", "accepted", "bounds", "indices", "invalid",
                          "conv", "state", "temporal", "source_slots")
                  .outputs("normed", "conv_ref", "state_ref");
    const auto tokens = dim("packed", 0);
    AddRecyc(op, "normed", {tokens, CVal(8), CVal(128)}, DType::BF16);
    AddExtLike(op, "conv_ref", "conv", 3);
    AddExtLike(op, "state_ref", "state", 4);

    // 所有核共享完整输入视图；动态 slot 路由由设备端按 batch/head 解析。
    auto tNorm = op.outputTile("normed").tileDims("t", "h", "d");
    ReadsAll(tNorm, {{"packed", 2}, {"aux", 2}, {"g_b_w", 2}, {"weight", 2}, {"norm", 1},
                     {"a_log", 1}, {"bias", 1}, {"slots", 1}, {"accepted", 1}, {"bounds", 1},
                     {"indices", 1}, {"invalid", 1}, {"conv", 3}, {"state", 4},
                     {"temporal", 4}, {"source_slots", 1}});
    auto tConv = op.outputTile("conv_ref").tileDims("s", "w", "c");
    ReadsAll(tConv, {{"conv", 3}, {"packed", 2}, {"slots", 1}, {"accepted", 1}, {"invalid", 1},
                     {"bounds", 1}, {"indices", 1}, {"temporal", 4}, {"source_slots", 1}});
    auto tState = op.outputTile("state_ref").tileDims("s", "h", "v", "k");
    ReadsAll(tState, {{"state", 4}, {"indices", 1}, {"bounds", 1}, {"invalid", 1}, {"slots", 1},
                      {"accepted", 1}, {"conv", 3}, {"packed", 2}, {"aux", 2}, {"weight", 2},
                      {"a_log", 1}, {"bias", 1}, {"temporal", 4}, {"source_slots", 1}});
    return op;
}

std::vector<TileSize> TileKdaFgDirect(const OpTilingContext &ctx, KdaFgDirectTiling &data)
{
    const auto &in = ctx.inputs;
    if (in.size() != 16U || in[0].shape.size() != 2 || in[1].shape.size() != 2 ||
        in[2].shape.size() != 2 || in[3].shape.size() != 2 || in[4].shape.size() != 1 ||
        in[5].shape.size() != 1 || in[6].shape.size() != 1 || in[7].shape.size() != 1 ||
        in[8].shape.size() != 1 || in[9].shape.size() != 1 || in[10].shape.size() != 1 ||
        in[11].shape.size() != 1 || in[12].shape.size() != 3 || in[13].shape.size() != 4 ||
        in[14].shape.size() != 4 || in[15].shape.size() != 1) {
        throw std::runtime_error("Invalid kda_fg_conv_recurrent_onorm bindings");
    }
    const int64_t tokens = in[0].shape[0];
    const int64_t batch = in[7].shape[0];
    const int64_t width = batch > 0 ? tokens / batch : 0;
    const int64_t convSlots = in[12].shape[0];
    const int64_t stateSlots = in[13].shape[0];
    const int64_t temporalSlots = in[14].shape[0];
    const int64_t phase = ctx.attrs.get<int64_t>("phase", 0);

    const bool auxValid = (phase == 2)
        ? (in[1].dtype == DType::BF16 && in[1].shape[0] == tokens && in[1].shape[1] == 1024)
        : (in[1].dtype == DType::BF16 && in[1].shape[0] == 1024 && in[1].shape[1] == 128);
    if (phase < 0 || phase > 2 || (phase != 0 && batch != 1) ||
        batch < 1 || batch > 16 || tokens != batch * width || width < 2 || width > 8 ||
        in[0].dtype != DType::BF16 || in[0].shape[1] != 3336 ||
        !auxValid ||
        in[2].dtype != DType::BF16 || in[2].shape[0] != 1024 || in[2].shape[1] != 128 ||
        in[3].dtype != DType::BF16 || in[3].shape[0] != 4 || in[3].shape[1] != 3072 ||
        in[4].dtype != DType::BF16 || in[4].shape[0] != 128 ||
        in[5].dtype != DType::F32 || in[5].shape[0] != 8 ||
        in[6].dtype != DType::F32 || in[6].shape[0] != 1024 ||
        in[7].dtype != DType::I64 ||
        in[8].dtype != DType::I32 || in[8].shape[0] != batch ||
        in[9].dtype != DType::I32 || in[9].shape[0] != batch + 1 ||
        in[10].dtype != DType::I32 || in[10].shape[0] != tokens ||
        in[11].dtype != DType::U8 || in[11].shape[0] != batch ||
        in[12].dtype != DType::BF16 || convSlots <= 0 || convSlots > UINT32_MAX ||
        in[12].shape[1] != width + 2 || in[12].shape[2] != 3072 ||
        in[13].dtype != DType::F32 || stateSlots < tokens || stateSlots > UINT32_MAX ||
        in[13].shape[1] != 8 || in[13].shape[2] != 128 || in[13].shape[3] != 128 ||
        in[14].dtype != DType::F32 || temporalSlots <= 0 || temporalSlots > UINT32_MAX ||
        in[14].shape[1] != 8 || in[14].shape[2] != 128 || in[14].shape[3] != 128 ||
        in[15].dtype != DType::I64 || in[15].shape[0] != batch) {
        throw std::runtime_error("Invalid kda_fg_conv_recurrent_onorm geometry or dtype");
    }

    data = {
        static_cast<uint32_t>(batch),
        static_cast<uint32_t>(width),
        static_cast<uint32_t>(convSlots),
        static_cast<uint32_t>(stateSlots),
        static_cast<uint32_t>(temporalSlots),
        static_cast<uint32_t>(phase),
    };
    const uint16_t blocks = kdaFgMixBlocks(data.batch, data.phase);
    return {
        repeatedTile("normed", {tokens, 8, 128}, blocks),
        repeatedTile("conv_ref", {convSlots, width + 2, 3072}, blocks),
        repeatedTile("state_ref", {stateSlots, 8, 128, 128}, blocks),
    };
}

}  // namespace mk::operators

MK_REGISTER_MIX_OP(kda_fg_conv_recurrent_onorm, kda_fg_conv_recurrent_onorm, 3,
                   KdaFgDirectTiling, DefineKdaFgDirectSchema, TileKdaFgDirect);
