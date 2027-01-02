#include "common/register_macros.h"

namespace mk::operators {

struct ClippedSwigluMxTiling {
    uint32_t rows;
};

SchemaBuilder DefineClippedSwigluMx()
{
    auto op = schemaBuilder("clipped_swiglu_mx_quant").inputs("x").outputs("q", "scale");
    const auto rows = dim("x", 0);
    AddRecyc(op, "q", {rows, CVal(256)}, DType::FP8_E4M3);
    AddRecyc(op, "scale", {rows, CVal(4), CVal(2)}, DType::FP8_E8M0);
    auto tQ = op.outputTile("q").tileDims("row", "col");
    auto tS = op.outputTile("scale").tileDims("row", "col", "pair");
    ReadsAll(tQ, {{"x", 2}});
    ReadsAll(tS, {{"x", 2}});
    return op;
}

std::vector<TileSize> TileClippedSwigluMx(const OpTilingContext &ctx, ClippedSwigluMxTiling &data)
{
    if (ctx.inputs.size() != 1 || ctx.inputs[0].dtype != DType::BF16 ||
        ctx.inputs[0].shape.size() != 2 || ctx.inputs[0].shape[1] != 512) {
        throw std::runtime_error("clipped_swiglu_mx_quant input must be [rows, 512] BF16");
    }
    const int64_t rows = ctx.inputs[0].shape[0], blocks = ctx.attrs.get<int64_t>("blocks", 0);
    if (rows <= 0 || rows > 1024 || blocks <= 0 || blocks > 64 || blocks > rows) {
        throw std::runtime_error("clipped_swiglu_mx_quant rows or blocks out of range");
    }
    data.rows = uint32_t(rows);
    return {repeatedTile("q", {rows, 256}, blocks), repeatedTile("scale", {rows, 4, 2}, blocks)};
}
}  // namespace mk::operators

MK_REGISTER_VEC_OP(clipped_swiglu_mx_quant, mx_quant, 2,
                   ClippedSwigluMxTiling, DefineClippedSwigluMx, TileClippedSwigluMx);
