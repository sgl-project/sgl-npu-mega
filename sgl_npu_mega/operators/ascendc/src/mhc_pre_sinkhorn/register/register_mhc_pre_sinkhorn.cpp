#include "common/register_macros.h"

namespace mk::operators {

struct MhcSinkhornPreTiling {
    float normEps;
    float hcEps;
    float rmsEps;
    uint32_t rows;
    uint32_t projBlocks;
    uint32_t partWidth;
};

struct MhcPreProjTiling {
    uint32_t rows, blocks, phiStart, phiRows;
};

SchemaBuilder DefineMhcPreProj()
{
    auto op = schemaBuilder("mhc_pre_proj").inputs("x", "phi").outputs("partials");
    AddRecyc(op, "partials", {dim("x", 0), attr("logic_blocks"), attr("out_width")}, DType::F32);
    auto tile = op.outputTile("partials").tileDims("row", "blk", "col");
    ReadsAll(tile, {{"x", 3}, {"phi", 2}});
    return op;
}

std::vector<TileSize> TileMhcPreProj(const OpTilingContext &ctx, MhcPreProjTiling &data)
{
    const auto &in = ctx.inputs;
    if (in.size() != 2 || in[0].shape.size() != 3 || in[1].shape.size() != 2 ||
        in[0].dtype != DType::BF16 || in[1].dtype != DType::F32 ||
        in[0].shape[1] != 4 || in[0].shape[2] != 4096 || in[1].shape[0] != 24 || in[1].shape[1] != 16384) {
        throw std::runtime_error("mhc_pre_proj invalid input shape or dtype");
    }
    const int64_t rows = in[0].shape[0];
    const int64_t blocks = ctx.attrs.get<int64_t>("blocks", 0);
    const int64_t phiStart = ctx.attrs.get<int64_t>("phi_start", 0);
    const int64_t phiRows = ctx.attrs.get<int64_t>("phi_rows", 24);
    const int64_t outWidth = ctx.attrs.get<int64_t>("out_width", 32);
    const bool compactPre = (phiStart == 0 && phiRows == 4 && outWidth == 8);
    const bool post20Folded = (phiStart == 4 && phiRows == 20 && outWidth == 32 && blocks == 32);
    const int64_t expectedLogic = post20Folded ? 64 : blocks;
    const int64_t logicBlocks = ctx.attrs.get<int64_t>("logic_blocks", expectedLogic);
    const bool validSlice = compactPre || (phiStart == 4 && phiRows == 20 && outWidth == 32)
                         || (phiStart == 0 && phiRows == 24 && outWidth == 32);
    if (rows <= 0 || rows > 128 || (blocks != 16 && blocks != 32 && blocks != 64)
        || logicBlocks != expectedLogic || !validSlice) {
        throw std::runtime_error("mhc_pre_proj invalid rows, blocks, or projection slice");
    }
    data = {uint32_t(rows), uint32_t(blocks), uint32_t(phiStart), uint32_t(phiRows)};
    return {repeatedTile("partials", {rows, logicBlocks, outWidth}, blocks)};
}

SchemaBuilder DefineMhcSinkhornRms()
{
    auto op = schemaBuilder("mhc_sinkhorn_rms_norm")
        .inputs("x", "partials", "alpha", "bias", "gamma").outputs("out");
    AddRecyc(op, "out", {dim("x", 0), CVal(4096)}, DType::BF16);
    auto tile = op.outputTile("out").tileDims("row", "col");
    ReadsAll(tile, {{"x", 3}, {"partials", 3}, {"alpha", 1}, {"bias", 1}, {"gamma", 1}});
    return op;
}

std::vector<TileSize> TileMhcSinkhornRms(const OpTilingContext &ctx, MhcSinkhornPreTiling &data)
{
    const auto &in = ctx.inputs;
    data.normEps = static_cast<float>(ctx.attrs.get<double>("norm_eps", 0.0));
    data.hcEps = static_cast<float>(ctx.attrs.get<double>("hc_eps", 0.0));
    data.rmsEps = static_cast<float>(ctx.attrs.get<double>("rms_eps", 0.0));
    const int64_t blocks = ctx.attrs.get<int64_t>("blocks", 0);
    const bool rmsOk = data.rmsEps == 0.0f || (std::isnormal(data.rmsEps) && data.rmsEps > 0.0f);
    if (in.size() != 5 || in[0].shape.size() != 3 || in[1].shape.size() != 3 ||
        in[2].shape.size() != 1 || in[3].shape.size() != 1 || in[4].shape.size() != 1 ||
        in[0].dtype != DType::BF16 || in[1].dtype != DType::F32 || in[2].dtype != DType::F32 ||
        in[3].dtype != DType::F32 || in[4].dtype != DType::BF16 ||
        in[0].shape[1] != 4 || in[0].shape[2] != 4096 || in[1].shape[0] != in[0].shape[0] ||
        (in[1].shape[1] != 16 && in[1].shape[1] != 32 && in[1].shape[1] != 64) ||
        (in[1].shape[2] != 8 && in[1].shape[2] != 32) ||
        in[2].shape[0] != 3 || in[3].shape[0] != 24 || in[4].shape[0] != 4096 ||
        !std::isnormal(data.normEps) || data.normEps <= 0.0f ||
        !std::isnormal(data.hcEps) || data.hcEps <= 0.0f || !rmsOk) {
        throw std::runtime_error("mhc_sinkhorn_rms_norm invalid input shape, dtype, or params");
    }
    const int64_t rows = in[0].shape[0];
    if (rows <= 0 || rows > 128 || blocks <= 0 || blocks > 64 || blocks > rows) {
        throw std::runtime_error("mhc_sinkhorn_rms_norm rows or blocks out of range");
    }
    data.rows = static_cast<uint32_t>(rows);
    data.projBlocks = static_cast<uint32_t>(in[1].shape[1]);
    data.partWidth = static_cast<uint32_t>(in[1].shape[2]);
    return {repeatedTile("out", {rows, 4096}, blocks)};
}

struct MhcPostSinkhornTiling {
    float normEps, hcEps;
    uint32_t rows, projBlocks;
};

SchemaBuilder DefineMhcPostSinkhorn()
{
    auto op = schemaBuilder("mhc_post_sinkhorn")
        .inputs("partials", "alpha", "bias").outputs("h_post", "h_res");
    const auto rows = dim("partials", 0), four = CVal(4);
    AddRecyc(op, "h_post", {rows, four}, DType::F32);
    AddRecyc(op, "h_res", {rows, four, four}, DType::F32);
    auto tPost = op.outputTile("h_post").tileDims("row", "s");
    auto tRes = op.outputTile("h_res").tileDims("row", "i", "j");
    ReadsAll(tPost, {{"partials", 3}, {"alpha", 1}, {"bias", 1}});
    ReadsAll(tRes, {{"partials", 3}, {"alpha", 1}, {"bias", 1}});
    return op;
}

std::vector<TileSize> TileMhcPostSinkhorn(const OpTilingContext &ctx, MhcPostSinkhornTiling &data)
{
    const auto &in = ctx.inputs;
    data.normEps = static_cast<float>(ctx.attrs.get<double>("norm_eps", 0.0));
    data.hcEps = static_cast<float>(ctx.attrs.get<double>("hc_eps", 0.0));
    const int64_t blocks = ctx.attrs.get<int64_t>("blocks", 0);
    if (in.size() != 3 || in[0].shape.size() != 3 || in[1].shape.size() != 1 || in[2].shape.size() != 1 ||
        in[0].dtype != DType::F32 || in[1].dtype != DType::F32 || in[2].dtype != DType::F32 ||
        (in[0].shape[1] != 16 && in[0].shape[1] != 32 && in[0].shape[1] != 64) || in[0].shape[2] != 32 ||
        in[1].shape[0] != 3 || in[2].shape[0] != 24 ||
        !std::isnormal(data.normEps) || data.normEps <= 0 || !std::isnormal(data.hcEps) || data.hcEps <= 0) {
        throw std::runtime_error("mhc_post_sinkhorn invalid input shape, dtype, or params");
    }
    const int64_t rows = in[0].shape[0];
    if (rows <= 0 || rows > 128 || blocks <= 0 || blocks > 64 || blocks > rows) {
        throw std::runtime_error("mhc_post_sinkhorn rows or blocks out of range");
    }
    data.rows = uint32_t(rows);
    data.projBlocks = uint32_t(in[0].shape[1]);
    return {repeatedTile("h_post", {rows, 4}, blocks), repeatedTile("h_res", {rows, 4, 4}, blocks)};
}
}  // namespace mk::operators

MK_REGISTER_VEC_OP(mhc_pre_proj, mhc_pre_sinkhorn, 1,
                   MhcPreProjTiling, DefineMhcPreProj, TileMhcPreProj);
MK_REGISTER_VEC_OP_SRC(mhc_sinkhorn_rms_norm, mhc_pre_sinkhorn, mhc_sinkhorn, 1,
                       MhcSinkhornPreTiling, DefineMhcSinkhornRms, TileMhcSinkhornRms);
MK_REGISTER_VEC_OP_SRC(mhc_post_sinkhorn, mhc_pre_sinkhorn, mhc_sinkhorn, 2,
                       MhcPostSinkhornTiling, DefineMhcPostSinkhorn, TileMhcPostSinkhorn);
