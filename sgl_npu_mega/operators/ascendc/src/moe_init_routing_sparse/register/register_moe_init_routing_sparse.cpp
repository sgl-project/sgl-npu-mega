#include "common/register_macros.h"

namespace mk::operators {

struct SparseRoutingTiling {
    uint32_t routes, scatterBlocks;
};

SchemaBuilder DefineSparseRouting()
{
    auto op = schemaBuilder("moe_init_routing_sparse").inputs("x", "scale", "expert_ids");
    op.outputs("expanded_x", "expanded_scale", "expanded_row_idx", "sparse_groups");
    const auto routes = dim("expert_ids", 0) * dim("expert_ids", 1);
    AddRecyc(op, "expanded_x", {routes, dim("x", 1)}, DType::FP8_E4M3);
    AddRecyc(op, "expanded_scale", {routes, dim("scale", 1)}, DType::FP8_E8M0);
    AddRecyc(op, "expanded_row_idx", {routes}, DType::I32);
    AddRecyc(op, "sparse_groups", {CVal(288), CVal(2)}, DType::I64);
    auto tX = op.outputTile("expanded_x").tileDims("row", "col");
    auto tS = op.outputTile("expanded_scale").tileDims("row", "group");
    auto tR = op.outputTile("expanded_row_idx").tileDims("row");
    auto tG = op.outputTile("sparse_groups").tileDims("expert", "field");
    ReadsAll(tX, {{"x", 2}, {"expert_ids", 2}});
    ReadsAll(tS, {{"scale", 2}, {"expert_ids", 2}});
    ReadsAll(tR, {{"expert_ids", 2}});
    ReadsAll(tG, {{"expert_ids", 2}});
    return op;
}

std::vector<TileSize> TileSparseRouting(const OpTilingContext &ctx, SparseRoutingTiling &data)
{
    const auto &in = ctx.inputs;
    if (in.size() != 3 || in[0].shape.size() != 2 || in[1].shape.size() != 2 || in[2].shape.size() != 2 ||
        in[0].dtype != DType::FP8_E4M3 || (in[1].dtype != DType::U8 && in[1].dtype != DType::FP8_E8M0) ||
        in[2].dtype != DType::I32 || in[0].shape[1] != 4096 || in[1].shape[1] != 128 || in[2].shape[1] != 8 ||
        in[0].shape[0] != in[1].shape[0] || in[0].shape[0] != in[2].shape[0] ||
        in[0].shape[0] < 1 || in[0].shape[0] > 8) {
        throw std::runtime_error("moe_init_routing_sparse invalid input shape or dtype");
    }
    const int64_t tokens = in[0].shape[0], routes = tokens * 8;
    const int64_t maxBlocks = ctx.attrs.get<int64_t>("max_blocks", 64);
    if (maxBlocks < tokens + 1 || maxBlocks > 64) {
        throw std::runtime_error("moe_init_routing_sparse max_blocks must be in tokens+1..64");
    }
    // Small batches (1..8 tokens) fuse scatter and inverse per token: 1 core per token + 1 metadata core.
    const int64_t blocks = tokens + 1;
    data = {uint32_t(routes), uint32_t(tokens)};
    return {repeatedTile("expanded_x", {routes, 4096}, blocks),
            repeatedTile("expanded_scale", {routes, 128}, blocks),
            repeatedTile("expanded_row_idx", {routes}, blocks),
            repeatedTile("sparse_groups", {288, 2}, blocks)};
}
}  // namespace mk::operators

MK_REGISTER_VEC_OP(moe_init_routing_sparse, moe_init_routing_sparse, 4,
                   SparseRoutingTiling, DefineSparseRouting, TileSparseRouting);
