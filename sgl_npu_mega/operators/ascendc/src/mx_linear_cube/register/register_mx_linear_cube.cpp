#include "common/register_macros.h"

namespace mk::operators {

struct MxLinearCubeTiling {
    uint32_t rows;
    uint32_t k;
    uint32_t n;
    uint32_t nPad;
};

SchemaBuilder DefineMxLinearCubeSchema()
{
    auto op = schemaBuilder("mx_linear_cube")
                  .inputs("x", "xs", "w", "ws")
                  .outputs("y");
    const auto rows = dim("x", 0);
    const auto outCols = attr("n");
    AddRecyc(op, "y", {rows, outCols}, DType::BF16);
    auto tY = op.outputTile("y").tileDims("row", "col");
    ReadsAll(tY, {{"x", 2}, {"xs", 3}, {"w", 2}, {"ws", 3}});
    return op;
}

std::vector<TileSize> TileMxLinearCube(const OpTilingContext &ctx, MxLinearCubeTiling &data)
{
    const auto &in = ctx.inputs;
    if (in.size() != 4U || in[0].shape.size() != 2 || in[1].shape.size() != 3 ||
        in[2].shape.size() != 2 || in[3].shape.size() != 3) {
        throw std::runtime_error("Invalid mx_linear_cube bindings");
    }
    const int64_t rows = in[0].shape[0];
    const int64_t k = in[0].shape[1];
    const int64_t nPad = in[2].shape[0];
    const int64_t n = ctx.attrs.get<int64_t>("n", nPad);
    const auto isScale = [](DType dt) { return dt == DType::U8 || dt == DType::FP8_E8M0; };
    const bool validGeom =
        (k == 4096 && n == 3336 && nPad == 3344 && rows >= 1 && rows <= 128) ||
        (k == 8192 && n == 4096 && nPad == 4096 && rows >= 1 && rows <= 16) ||
        (k == 4096 && n == 19360 && nPad == 19360 && rows >= 1 && rows <= 16);
    if (!validGeom || in[0].dtype != DType::FP8_E4M3 || in[2].dtype != DType::FP8_E4M3 ||
        !isScale(in[1].dtype) || !isScale(in[3].dtype) ||
        in[1].shape[0] != rows || in[1].shape[1] != k / 64 || in[1].shape[2] != 2 ||
        in[2].shape[1] != k ||
        in[3].shape[0] != nPad || in[3].shape[1] != k / 64 || in[3].shape[2] != 2) {
        throw std::runtime_error("Invalid mx_linear_cube geometry or dtype");
    }
    data = {
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(k),
        static_cast<uint32_t>(n),
        static_cast<uint32_t>(nPad),
    };
    return {repeatedTile("y", {rows, n}, 32)};
}

}  // namespace mk::operators

MK_REGISTER_CUBE_OP(mx_linear_cube, mx_linear_cube, 1,
                    MxLinearCubeTiling, DefineMxLinearCubeSchema, TileMxLinearCube);
