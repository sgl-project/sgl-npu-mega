#include "common/register_macros.h"
#include "op_host/moe_init_routing_tiling.h"

namespace mk::operators {

static SchemaBuilder defineMoeInitRoutingSchema()
{
    auto op = schemaBuilder("moe_init_routing")
        .inputs("x", "scale", "expert_ids")
        .outputs("expanded_x", "expanded_scale", "expanded_row_idx", "expert_counts");

    const auto routes = dim("expert_ids", 0) * dim("expert_ids", 1);
    op.output("expanded_x").like(op.input("x")).shape({routes, dim("x", 1)}).dtype(DType::FP8_E4M3).poolHint(MemoryPool::Recyclable);
    op.output("expanded_scale").like(op.input("scale")).shape({routes, dim("scale", 1), dim("scale", 2)}).dtype(DType::U8).poolHint(MemoryPool::Recyclable);
    AddRecyc(op, "expanded_row_idx", {routes}, DType::I32);
    AddRecyc(op, "expert_counts", {attr("num_experts")}, DType::I64);

    auto tX = op.outputTile("expanded_x").tileDims("m", "n");
    ReadsAll(tX, {{"x", 2}, {"scale", 3}, {"expert_ids", 2}});
    auto tS = op.outputTile("expanded_scale").tileDims("m", "n", "pair");
    ReadsAll(tS, {{"scale", 3}, {"expert_ids", 2}});
    auto tR = op.outputTile("expanded_row_idx").tileDims("m");
    ReadsAll(tR, {{"expert_ids", 2}});
    auto tC = op.outputTile("expert_counts").tileDims("e");
    ReadsAll(tC, {{"expert_ids", 2}});
    return op;
}

static std::vector<TileSize> MoeInitRoutingTilingFunc(
    const OpTilingContext &ctx,
    MoeInitRoutingTilingData &tilingData)
{
    if (ctx.inputs.size() < 3) {
        throw std::runtime_error("moe_init_routing expects x, scale and expert_ids inputs");
    }
    const auto &xShape = ctx.inputs[0].shape;
    const auto &scaleShape = ctx.inputs[1].shape;
    const auto &idsShape = ctx.inputs[2].shape;
    if (xShape.size() != 2 || idsShape.size() != 2 || scaleShape.size() != 3) {
        throw std::runtime_error("moe_init_routing expects x[rows,width], scale[rows,width/64,2], expert_ids[rows,topk]");
    }
    const int64_t rows = idsShape[0], width = xShape[1], topk = idsShape[1];
    const int64_t experts = ctx.attrs.get<int64_t>("num_experts", 0);
    const int64_t routes = rows * topk;
    const int64_t scaleDim1 = scaleShape[1], scaleDim2 = scaleShape[2];
    if (rows <= 0 || width <= 0 || topk <= 0 || experts <= 0) {
        throw std::runtime_error("moe_init_routing requires positive rows/width/topk/experts");
    }
    const bool alignedRow = topk == static_cast<int64_t>(kMoeInitRoutingDmaAlign / sizeof(int32_t));
    const bool shareRows = alignedRow && ctx.attrs.get<int64_t>("share_rows", 0) == 1;
    const int64_t maxRoutes = shareRows ? static_cast<int64_t>(kMoeInitRoutingMaxRoutes)
                                        : static_cast<int64_t>(kMoeInitRoutingLegacyMaxRoutes);
    if (routes > maxRoutes) {
        throw std::runtime_error("moe_init_routing route count exceeds the direct-routing window");
    }
    constexpr int64_t kUbBudget = 240 * 1024;
    const int64_t keysBytes = (4 * routes + 255) & ~255LL;
    constexpr int64_t kSimdScratchBytes = 768 + 64 * 256;
    if (width > kUbBudget || experts > kUbBudget ||
        keysBytes + 4 * routes + kSimdScratchBytes + 8 * experts + 2 * (width + width / kMoeInitRoutingScaleBlock) > kUbBudget) {
        throw std::runtime_error("moe_init_routing exceeds the vector UB budget");
    }
    if (routes % 8 != 0 || width % 1024 != 0 || experts % static_cast<int64_t>(kMoeInitRoutingGroupTile) != 0 ||
        scaleDim1 * scaleDim2 != width / static_cast<int64_t>(kMoeInitRoutingScaleBlock) ||
        xShape[0] != rows || scaleShape[0] != rows) {
        throw std::runtime_error("moe_init_routing invalid shape alignment or scale bytes");
    }

    int64_t blocks = std::max<int64_t>(1, ctx.attrs.get<int64_t>("blocks", 1));
    blocks = std::min<int64_t>(blocks, shareRows ? 72 : 64);

    tilingData = {
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(width),
        static_cast<uint32_t>(topk),
        static_cast<uint32_t>(experts),
        static_cast<uint32_t>(routes),
        static_cast<uint32_t>(blocks),
        static_cast<uint32_t>(width / kMoeInitRoutingScaleBlock),
        kMoeInitRoutingGroupTile,
        shareRows ? 1U : 0U,
    };
    return {
        repeatedTile("expanded_x", {routes, width}, blocks),
        repeatedTile("expanded_scale", {routes, scaleDim1, scaleDim2}, blocks),
        repeatedTile("expanded_row_idx", {routes}, blocks),
        repeatedTile("expert_counts", {experts}, blocks),
    };
}

}  // namespace mk::operators

MK_REGISTER_VEC_OP(moe_init_routing, moe_init_routing, 4, MoeInitRoutingTilingData,
                   defineMoeInitRoutingSchema, MoeInitRoutingTilingFunc);
