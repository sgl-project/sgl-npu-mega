#include "common/register_macros.h"
#include "dsa_kpool_write_fused/register/op_host/dsa_kpool_write_fused.h"

namespace mk::operators {

SchemaBuilder defineKPoolWriteFused()
{
    auto op = schemaBuilder("dsa_kpool_write_fused")
        .inputs("index_k", "index_scale", "tail_key", "tail_score",
                "key", "score", "ape",
                "tail_rows", "active", "pool_rows", "cache_rows", "completed")
        .outputs("index_k_ref", "index_scale_ref", "tail_key_ref", "tail_score_ref");
    const char *inNames[4] = {"index_k", "index_scale", "tail_key", "tail_score"};
    const char *outNames[4] = {"index_k_ref", "index_scale_ref", "tail_key_ref", "tail_score_ref"};
    for (int i = 0; i < 4; ++i) {
        AddExtLike(op, outNames[i], inNames[i], 2);
        auto tile = op.outputTile(outNames[i]).tileDims("slot", "column");
        ReadsAll(tile, {{"index_k", 2}, {"index_scale", 2}, {"tail_key", 2}, {"tail_score", 2},
                        {"key", 2}, {"score", 2}, {"ape", 2},
                        {"tail_rows", 1}, {"active", 1}, {"pool_rows", 1}, {"cache_rows", 1}, {"completed", 1}});
    }
    return op;
}

std::vector<TileSize> tileKPoolWriteFused(const OpTilingContext &ctx, DsaKpoolWriteFusedTiling &data)
{
    const auto &in = ctx.inputs;
    if (in.size() != 12) throw std::runtime_error("dsa_kpool_write_fused expects 12 inputs");
    for (int i = 0; i < 12; ++i) {
        if (in[i].shape.size() != (i < 7 ? 2u : 1u)) {
            throw std::runtime_error("dsa_kpool_write_fused input rank mismatch");
        }
    }
    const int64_t indexSlots = in[0].shape[0], tailSlots = in[2].shape[0];
    const int64_t totalTokens = in[4].shape[0], totalPools = in[10].shape[0];
    if (indexSlots <= 0 || indexSlots > UINT32_MAX || tailSlots <= 0 || tailSlots > UINT32_MAX ||
        totalTokens <= 0 || totalTokens > 128 || totalPools <= 0 || totalPools > 64 ||
        in[0].shape[1] != 128 || in[1].shape[0] != indexSlots || in[1].shape[1] != 1 ||
        in[2].shape[1] != 128 || in[3].shape[0] != tailSlots || in[3].shape[1] != 128 ||
        in[4].shape[1] != 128 || in[5].shape[0] != totalTokens || in[5].shape[1] != 128 ||
        in[6].shape[0] != 4 || in[6].shape[1] != 128 ||
        in[7].shape[0] != totalTokens || in[8].shape[0] != totalTokens ||
        in[9].shape[0] != 4 * totalPools || in[11].shape[0] != totalPools ||
        in[0].dtype != DType::FP8_E4M3 || in[1].dtype != DType::F32 ||
        in[2].dtype != DType::BF16 || in[3].dtype != DType::BF16 ||
        in[4].dtype != DType::BF16 || in[5].dtype != DType::BF16 || in[6].dtype != DType::F32 ||
        in[7].dtype != DType::I64 || in[8].dtype != DType::U8 ||
        in[9].dtype != DType::I64 || in[10].dtype != DType::I64 || in[11].dtype != DType::U8) {
        throw std::runtime_error("dsa_kpool_write_fused input shape or dtype mismatch");
    }
    const int64_t blocks = ctx.attrs.get<int64_t>("blocks", std::min<int64_t>(std::max(totalTokens, totalPools), 64));
    if (blocks <= 0 || blocks > 64) throw std::runtime_error("dsa_kpool_write_fused blocks out of range");
    data = {uint32_t(indexSlots), uint32_t(tailSlots), uint32_t(totalTokens), uint32_t(totalPools)};
    return {repeatedTile("index_k_ref", {indexSlots, 128}, blocks),
            repeatedTile("index_scale_ref", {indexSlots, 1}, blocks),
            repeatedTile("tail_key_ref", {tailSlots, 128}, blocks),
            repeatedTile("tail_score_ref", {tailSlots, 128}, blocks)};
}
}  // namespace mk::operators

MK_REGISTER_VEC_OP(dsa_kpool_write_fused, dsa_kpool_write_fused, 4,
                   DsaKpoolWriteFusedTiling, defineKPoolWriteFused, tileKPoolWriteFused);
