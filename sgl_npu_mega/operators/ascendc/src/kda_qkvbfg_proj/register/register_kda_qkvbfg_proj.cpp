#include "common/register_macros.h"

namespace mk::operators {

struct KdaQkvbfgProjTiling {
    uint32_t rows;
    uint32_t k;
    uint32_t n;
};

SchemaBuilder DefineKdaQkvbfgProjSchema()
{
    auto op = schemaBuilder("kda_qkvbfg_proj")
                  .inputs("x", "weight")
                  .outputs("y");
    const auto rows = dim("x", 0);
    const auto cols = dim("weight", 0);
    AddRecyc(op, "y", {rows, cols}, DType::BF16);
    auto tY = op.outputTile("y").tileDims("row", "col");
    ReadsAll(tY, {{"x", 2}, {"weight", 2}});
    return op;
}

std::vector<TileSize> TileKdaQkvbfgProj(const OpTilingContext &ctx, KdaQkvbfgProjTiling &data)
{
    const auto &in = ctx.inputs;
    if (in.size() != 2U || in[0].shape.size() != 2 || in[1].shape.size() != 2) {
        throw std::runtime_error("Invalid kda_qkvbfg_proj bindings");
    }
    const int64_t rows = in[0].shape[0];
    const int64_t k = in[0].shape[1];
    const int64_t n = in[1].shape[0];
    const bool validGeom = (k == 4096 && n == 3336) || (k == 1024 && n == 4096) ||
                           (k == 8192 && n == 4096) || (k == 4096 && n == 19360 && rows <= 16);
    if (rows < 1 || rows > 128 || !validGeom ||
        in[0].dtype != DType::BF16 || in[1].dtype != DType::BF16 || in[1].shape[1] != k) {
        throw std::runtime_error("Invalid kda_qkvbfg_proj geometry or dtype");
    }
    data = {static_cast<uint32_t>(rows), static_cast<uint32_t>(k), static_cast<uint32_t>(n)};
    return {repeatedTile("y", {rows, n}, 32)};
}

}  // namespace mk::operators

MK_REGISTER_CUBE_OP(kda_qkvbfg_proj, kda_qkvbfg_proj, 1,
                    KdaQkvbfgProjTiling, DefineKdaQkvbfgProjSchema, TileKdaQkvbfgProj);
