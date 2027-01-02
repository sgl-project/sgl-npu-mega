#include "common/register_macros.h"

namespace mk::operators {

struct MxGroupedMlpTiling {
    uint32_t sparse;
    uint32_t numExperts;
    uint32_t rows;
};

SchemaBuilder DefineMlpSchema(bool dense)
{
    auto op = (dense ? schemaBuilder("mx_grouped_mlp_dense") : schemaBuilder("mx_grouped_mlp"))
                  .inputs("x", "sc", "w13", "ws13", "w2", "ws2", "cnt")
                  .outputs("y")
                  .workspaces("scratch");
    const auto rows = dim("x", 0);
    AddRecyc(op, "y", {rows, CVal(4096)}, DType::BF16);
    // 常驻 L2 私有复用缓冲：actQ (rows*256B) + actS (rows*8B)；
    // 通用核在尾波展宽路径额外使用 wsSPart (32*4*32=4096B) 与 wsS2 (32*8=256B)，总计 4352B（rows>=40 时 120B/行即足够）。
    op.workspace("scratch").dtype(DType::U8).shape({rows, CVal(dense ? 264 : 384)}).poolHint(MemoryPool::Recyclable);
    auto tile = op.outputTile("y").tileDims("row", "col");
    ReadsAll(tile, {{"x", 2}, {"sc", 3}, {"w13", 3}, {"ws13", 4}, {"w2", 3}, {"ws2", 4}, {"cnt", 1}});
    return op;
}

SchemaBuilder DefineMxGroupedMlp() { return DefineMlpSchema(false); }
SchemaBuilder DefineMxGroupedMlpDense() { return DefineMlpSchema(true); }

std::vector<TileSize> TileMxGroupedMlp(const OpTilingContext &ctx, MxGroupedMlpTiling &data)
{
    const auto &in = ctx.inputs;
    if (in.size() != 7 || in[0].shape.size() != 2 || in[1].shape.size() != 3 ||
        in[2].shape.size() != 3 || in[3].shape.size() != 4 ||
        in[4].shape.size() != 3 || in[5].shape.size() != 4 ||
        in[6].shape.size() != 1) {
        throw std::runtime_error("mx_grouped_mlp invalid input count or ranks");
    }
    const int64_t rows = in[0].shape[0];
    const int64_t k = in[0].shape[1];
    const int64_t sparse = ctx.attrs.get<int64_t>("sparse", 0);
    const int64_t experts = in[2].shape[0];
    const auto isScale = [](DType dt) { return dt == DType::U8 || dt == DType::FP8_E8M0; };
    const bool validShape = (k == 4096) && experts > 0 &&
                            ((sparse == 1 && rows >= 8 && rows <= 64 && (rows % 8) == 0 && in[6].shape[0] == experts * 2) ||
                             (sparse == 0 && rows >= 8 && rows <= 1024 && (rows % 8) == 0 && in[6].shape[0] == experts));
    if (!validShape || !isScale(in[1].dtype) || !isScale(in[3].dtype) || !isScale(in[5].dtype) ||
        in[0].dtype != DType::FP8_E4M3 || in[2].dtype != DType::FP8_E4M3 ||
        in[4].dtype != DType::FP8_E4M3 || in[6].dtype != DType::I64 ||
        in[1].shape[0] != rows || in[1].shape[1] != 64 || in[1].shape[2] != 2 ||
        in[2].shape[1] != 512 || in[2].shape[2] != 4096 ||
        in[3].shape[0] != experts || in[3].shape[1] != 512 || in[3].shape[2] != 64 || in[3].shape[3] != 2 ||
        in[4].shape[0] != experts || in[4].shape[1] != 4096 || in[4].shape[2] != 256 ||
        in[5].shape[0] != experts || in[5].shape[1] != 4096 || in[5].shape[2] != 4 || in[5].shape[3] != 2) {
        throw std::runtime_error("mx_grouped_mlp invalid input shape, dtype, or routing window");
    }
    data = {static_cast<uint32_t>(sparse), static_cast<uint32_t>(experts), static_cast<uint32_t>(rows)};
    return {repeatedTile("y", {rows, 4096}, 32)};
}

std::vector<TileSize> TileMxGroupedMlpDense(const OpTilingContext &ctx, MxGroupedMlpTiling &data)
{
    auto tiles = TileMxGroupedMlp(ctx, data);
    if (data.sparse != 0 || data.numExperts != 288 ||
        (data.rows != 384 && data.rows != 768 && data.rows != 1024)) {
        throw std::runtime_error("mx_grouped_mlp_dense requires 288 counts and 384, 768, or 1024 routes");
    }
    return tiles;
}

}  // namespace mk::operators

MK_REGISTER_MIX_OP(mx_grouped_mlp, mx_grouped_mlp, 1,
                   MxGroupedMlpTiling, DefineMxGroupedMlp, TileMxGroupedMlp);
MK_REGISTER_MIX_OP_SRC(mx_grouped_mlp_dense, mx_grouped_mlp, mx_grouped_mlp, 1,
                       MxGroupedMlpTiling, DefineMxGroupedMlpDense, TileMxGroupedMlpDense);
