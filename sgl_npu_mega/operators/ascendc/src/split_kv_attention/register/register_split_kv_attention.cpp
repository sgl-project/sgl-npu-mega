#include "common/register_macros.h"

namespace mk::operators {

struct SplitKvPrepareTiling {
    uint32_t rows, heads, dim, sparseSize, chunk, parts, pageSlots, skipMeta;
};

SchemaBuilder DefineSplitKvPrepare()
{
    auto op = schemaBuilder("split_kv_prepare")
        .inputs("q", "indices", "pages", "kv_lens")
        .outputs("q_rep", "idx_sp", "pages_sp", "kv_lens_sp");
    const auto parts = attr("parts"), virtRows = dim("q", 0) * parts;
    AddRecyc(op, "q_rep", {virtRows, dim("q", 1), dim("q", 2)}, DType::BF16);
    AddRecyc(op, "idx_sp", {virtRows, CVal(1), attr("chunk")}, DType::I32);
    AddRecyc(op, "pages_sp", {parts, dim("pages", 1)}, DType::I32);
    AddRecyc(op, "kv_lens_sp", {parts}, DType::I32);
    auto tQ = op.outputTile("q_rep").tileDims("row", "head", "dim");
    auto tI = op.outputTile("idx_sp").tileDims("row", "one", "col");
    auto tP = op.outputTile("pages_sp").tileDims("part", "slot");
    auto tK = op.outputTile("kv_lens_sp").tileDims("part");
    ReadsAll(tQ, {{"q", 3}});
    ReadsAll(tI, {{"indices", 3}});
    ReadsAll(tP, {{"pages", 2}});
    ReadsAll(tK, {{"kv_lens", 1}});
    return op;
}

std::vector<TileSize> TileSplitKvPrepare(const OpTilingContext &ctx, SplitKvPrepareTiling &data)
{
    const auto &in = ctx.inputs;
    const int64_t parts = ctx.attrs.get<int64_t>("parts", 0);
    const int64_t chunk = ctx.attrs.get<int64_t>("chunk", 0);
    const int64_t blocks = ctx.attrs.get<int64_t>("blocks", 0);
    const int64_t skipMeta = ctx.attrs.get<int64_t>("skip_meta", 0);
    if (in.size() != 4 || in[0].shape.size() != 3 || in[1].shape.size() != 3 ||
        in[2].shape.size() != 2 || in[3].shape.size() != 1 ||
        in[0].dtype != DType::BF16 || in[1].dtype != DType::I32 ||
        in[2].dtype != DType::I32 || in[3].dtype != DType::I32) {
        throw std::runtime_error("split_kv_prepare invalid input count, rank, or dtype");
    }
    const int64_t rows = in[0].shape[0], heads = in[0].shape[1], headDim = in[0].shape[2];
    const int64_t sparseSize = in[1].shape[2], pageSlots = in[2].shape[1];
    if (parts < 2 || parts > 16 || sparseSize <= 0 || sparseSize > 4096) {
        throw std::runtime_error("split_kv_prepare split parts or sparse size out of range");
    }
    const int64_t expectChunk = ((((sparseSize + 63) / 64) + parts - 1) / parts) * 64;
    if (rows <= 0 || rows > 8 || heads <= 0 || heads > 16 || headDim != 512 ||
        in[1].shape[0] != rows || in[1].shape[1] != 1 ||
        in[2].shape[0] != 1 || pageSlots <= 0 || pageSlots > 4096 || in[3].shape[0] != 1 ||
        chunk != expectChunk || chunk > 1024 ||
        blocks <= 0 || blocks > 64 || (skipMeta != 0 && skipMeta != 1)) {
        throw std::runtime_error("split_kv_prepare shape, split params, or blocks out of range");
    }
    data = {uint32_t(rows), uint32_t(heads), uint32_t(headDim), uint32_t(sparseSize),
            uint32_t(chunk), uint32_t(parts), uint32_t(pageSlots), uint32_t(skipMeta)};
    const int64_t virtRows = rows * parts;
    return {repeatedTile("q_rep", {virtRows, heads, headDim}, blocks),
            repeatedTile("idx_sp", {virtRows, 1, chunk}, blocks),
            repeatedTile("pages_sp", {parts, pageSlots}, blocks),
            repeatedTile("kv_lens_sp", {parts}, blocks)};
}

struct AttentionLseMergeTiling {
    uint32_t rows, heads, dim, parts, preloadWeights;
};

SchemaBuilder DefineAttentionLseMerge()
{
    auto op = schemaBuilder("attention_lse_merge")
        .inputs("partial_out", "softmax_max", "softmax_sum").outputs("out");
    AddRecyc(op, "out", {attr("rows"), dim("partial_out", 1), dim("partial_out", 2)}, DType::BF16);
    auto tile = op.outputTile("out").tileDims("row", "head", "dim");
    ReadsAll(tile, {{"partial_out", 3}, {"softmax_max", 3}, {"softmax_sum", 3}});
    return op;
}

std::vector<TileSize> TileAttentionLseMerge(const OpTilingContext &ctx, AttentionLseMergeTiling &data)
{
    const auto &in = ctx.inputs;
    const int64_t rows = ctx.attrs.get<int64_t>("rows", 0);
    const int64_t parts = ctx.attrs.get<int64_t>("parts", 0);
    const int64_t blocks = ctx.attrs.get<int64_t>("blocks", 0);
    if (in.size() != 3 || in[0].shape.size() != 3 || in[1].shape.size() != 3 || in[2].shape.size() != 3 ||
        in[0].dtype != DType::BF16 || in[1].dtype != DType::F32 || in[2].dtype != DType::F32) {
        throw std::runtime_error("attention_lse_merge invalid input shape or dtype");
    }
    const int64_t virtRows = in[0].shape[0], heads = in[0].shape[1], headDim = in[0].shape[2];
    if (rows <= 0 || rows > 8 || parts < 2 || parts > 16 || virtRows != rows * parts ||
        heads <= 0 || heads > 16 || headDim != 512 ||
        in[1].shape[0] != 1 || in[1].shape[1] != virtRows || in[1].shape[2] != heads ||
        in[2].shape[0] != 1 || in[2].shape[1] != virtRows || in[2].shape[2] != heads ||
        blocks <= 0 || blocks > 64 || blocks > rows * heads) {
        throw std::runtime_error("attention_lse_merge geometry or blocks out of range");
    }
    const auto preload = ctx.attrs.get<int64_t>("preload_weights", 0);
    if (preload != 0 && (preload != 1 || (parts != 5 && parts != 8))) {
        throw std::runtime_error("attention_lse_merge invalid preload schedule");
    }
    data = {uint32_t(rows), uint32_t(heads), uint32_t(headDim), uint32_t(parts), uint32_t(preload)};
    return {repeatedTile("out", {rows, heads, headDim}, blocks)};
}
}  // namespace mk::operators

MK_REGISTER_VEC_OP(split_kv_prepare, split_kv_attention, 4,
                   SplitKvPrepareTiling, DefineSplitKvPrepare, TileSplitKvPrepare);
MK_REGISTER_VEC_OP(attention_lse_merge, split_kv_attention, 1,
                   AttentionLseMergeTiling, DefineAttentionLseMerge, TileAttentionLseMerge);
