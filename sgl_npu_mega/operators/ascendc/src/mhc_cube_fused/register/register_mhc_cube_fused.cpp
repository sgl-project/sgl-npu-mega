#include "common/register_macros.h"

namespace mk::operators {

struct MhcCubeTiling {
    float normEps;
    float hcEps;
    float rmsEps;
    uint32_t rows;
    uint32_t dualMx;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

// 校验 32-AIC Hi+Lo Dual-BF16 Split-K + 64-AIV 融合 mHC+RMSNorm+MX 算子的输入契约。
inline void FillMhcCubeTiling(const OpTilingContext &ctx, MhcCubeTiling &data, int64_t dualMx)
{
    const auto &in = ctx.inputs;
    data.normEps = static_cast<float>(ctx.attrs.get<double>("norm_eps", 0.0));
    data.hcEps = static_cast<float>(ctx.attrs.get<double>("hc_eps", 0.0));
    data.rmsEps = static_cast<float>(ctx.attrs.get<double>("rms_eps", 0.0));
    if (in.size() != 5 || in[0].shape.size() != 3 || in[1].shape.size() != 3 ||
        in[2].shape.size() != 1 || in[3].shape.size() != 1 || in[4].shape.size() != 1 ||
        in[0].dtype != DType::BF16 || in[1].dtype != DType::BF16 || in[2].dtype != DType::F32 ||
        in[3].dtype != DType::F32 || in[4].dtype != DType::BF16 ||
        in[0].shape[0] <= 0 || in[0].shape[0] > 128 || in[0].shape[1] != 4 || in[0].shape[2] != 4096 ||
        in[1].shape[0] != 32 || in[1].shape[1] != 48 || in[1].shape[2] != 512 ||
        in[2].shape[0] != 3 || in[3].shape[0] != 24 || in[4].shape[0] != 4096 ||
        !std::isnormal(data.normEps) || data.normEps <= 0.0f ||
        !std::isnormal(data.hcEps) || data.hcEps <= 0.0f ||
        !std::isnormal(data.rmsEps) || data.rmsEps <= 0.0f ||
        (dualMx != 0 && dualMx != 1)) {
        throw std::runtime_error("mhc_cube_dual_mx invalid input shape, dtype, or params");
    }
    data.rows = static_cast<uint32_t>(in[0].shape[0]);
    data.dualMx = static_cast<uint32_t>(dualMx);
    data.pad0 = 0U;
    data.pad1 = 0U;
    data.pad2 = 0U;
}

SchemaBuilder DefineMhcCubeDualMx()
{
    auto op = schemaBuilder("mhc_cube_dual_mx")
                  .inputs("x", "phi_hilo", "alpha", "bias", "gamma")
                  .outputs("norm_bf16", "shared", "shared_scale", "routed", "routed_scale", "h_post", "h_res")
                  .workspaces("scratch");
    const auto rows = dim("x", 0), four = CVal(4);
    const std::initializer_list<std::pair<const char *, int>> deps = {
        {"x", 3}, {"phi_hilo", 3}, {"alpha", 1}, {"bias", 1}, {"gamma", 1}
    };
    AddDualMxOutputs(op, rows, CVal(4096), deps);
    AddRecyc(op, "h_post", {rows, four}, DType::F32);
    AddRecyc(op, "h_res", {rows, four, four}, DType::F32);
    op.workspace("scratch").dtype(DType::F32).shape({rows, CVal(1536)}).poolHint(MemoryPool::Recyclable);
    auto tPost = op.outputTile("h_post").tileDims("row", "s");
    auto tRes = op.outputTile("h_res").tileDims("row", "i", "j");
    ReadsAll(tPost, deps);
    ReadsAll(tRes, deps);
    return op;
}

std::vector<TileSize> TileMhcCubeDualMx(const OpTilingContext &ctx, MhcCubeTiling &data)
{
    FillMhcCubeTiling(ctx, data, ctx.attrs.get<int64_t>("dual_mx", 1));
    const int64_t rows = static_cast<int64_t>(data.rows);
    auto tiles = DualMxTiles(rows, 32, 4096);
    tiles.push_back(repeatedTile("h_post", {rows, 4}, 32));
    tiles.push_back(repeatedTile("h_res", {rows, 4, 4}, 32));
    return tiles;
}

}  // namespace mk::operators

MK_REGISTER_MIX_OP_SRC(mhc_cube_dual_mx, mhc_cube_fused, mhc_cube_fused, 7,
                       MhcCubeTiling, DefineMhcCubeDualMx, TileMhcCubeDualMx);
