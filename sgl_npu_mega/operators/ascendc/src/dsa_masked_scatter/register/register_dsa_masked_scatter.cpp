#include "common/register_macros.h"
#include "dsa_masked_scatter/register/op_host/dsa_masked_scatter_tiling.h"

namespace mk::operators {

SchemaBuilder defineDsaMaskedScatter()
{
    auto op = schemaBuilder("dsa_masked_scatter")
        .inputs("table", "rows", "mask", "values")
        .outputs("table_ref");
    AddExtLike(op, "table_ref", "table", 2);
    // Indexed scatter writes an external alias. The full table dependency also
    // orders prior readers and subsequent KPool or attention consumers.
    auto tile = op.outputTile("table_ref").tileDims("slot", "column");
    ReadsAll(tile, {{"table", 2}, {"rows", 1}, {"mask", 1}, {"values", 2}});
    return op;
}

std::vector<TileSize> tileDsaMaskedScatter(const OpTilingContext &ctx, DsaMaskedScatterTiling &data)
{
    const auto &in = ctx.inputs;
    if (in.size() != 4 || in[0].shape.size() != 2 || in[1].shape.size() != 1 ||
        in[2].shape.size() != 1 || in[3].shape.size() != 2) {
        throw std::runtime_error("Invalid DSA masked scatter bindings");
    }
    const int64_t slots = in[0].shape[0], cols = in[0].shape[1], rows = in[1].shape[0];
    const auto dtype = in[0].dtype;
    if (slots <= 0 || slots > std::numeric_limits<uint32_t>::max() || cols <= 0 ||
        (dtype != DType::BF16 && dtype != DType::F32 && dtype != DType::U8 && dtype != DType::FP8_E4M3) || in[3].dtype != dtype ||
        rows <= 0 || rows > kDsaScatterMaxRows || in[2].shape[0] != rows ||
        in[3].shape[0] != rows || in[3].shape[1] != cols ||
        (in[1].dtype != DType::I32 && in[1].dtype != DType::I64) || in[2].dtype != DType::U8) {
        throw std::runtime_error("Invalid DSA masked scatter geometry or dtype");
    }
    const uint32_t elemBytes = dtype == DType::F32 ? 4 : (dtype == DType::BF16 ? 2 : 1);
    if (cols > kDsaScatterMaxRowBytes / elemBytes) {
        throw std::runtime_error("DSA masked scatter row exceeds the UB window");
    }
    const auto blocks = std::clamp<int64_t>(ctx.attrs.get<int64_t>("blocks", 1), 1, rows);
    data = {uint32_t(rows), uint32_t(slots), uint32_t(cols) * elemBytes,
            in[1].dtype == DType::I64 ? 8u : 4u, ctx.attrs.get<int64_t>("protect_zero", 0) ? 1u : 0u};
    return {repeatedTile("table_ref", {slots, cols}, blocks)};
}

SchemaBuilder definePackScatterRope0()
{
    auto op = schemaBuilder("pack_scatter_dsa_fp8_rope0")
        .inputs("table", "rows", "mask", "values", "scales")
        .outputs("table_ref");
    AddExtLike(op, "table_ref", "table", 2);
    auto tile = op.outputTile("table_ref").tileDims("slot", "column");
    ReadsAll(tile, {{"table", 2}, {"rows", 1}, {"mask", 1}, {"values", 2}, {"scales", 2}});
    return op;
}

std::vector<TileSize> tilePackScatterRope0(const OpTilingContext &ctx, DsaMaskedScatterTiling &data)
{
    const auto &in = ctx.inputs;
    if (in.size() != 5 || in[0].shape.size() != 2 || in[1].shape.size() != 1 ||
        in[2].shape.size() != 1 || in[3].shape.size() != 2 || in[4].shape.size() != 2) {
        throw std::runtime_error("Invalid RoPE0 scatter bindings");
    }
    const int64_t slots = in[0].shape[0], rows = in[1].shape[0];
    if (slots <= 0 || slots > UINT32_MAX || in[0].shape[1] != 528 ||
        rows <= 0 || rows > kDsaScatterMaxRows || in[2].shape[0] != rows ||
        in[3].shape[0] != rows || in[3].shape[1] != 512 || in[4].shape[0] != rows || in[4].shape[1] != 4 ||
        in[0].dtype != DType::FP8_E4M3 || in[3].dtype != DType::FP8_E4M3 || in[4].dtype != DType::F32 ||
        (in[1].dtype != DType::I32 && in[1].dtype != DType::I64) || in[2].dtype != DType::U8) {
        throw std::runtime_error("Invalid RoPE0 scatter geometry or dtype");
    }
    data = {uint32_t(rows), uint32_t(slots), 528u, in[1].dtype == DType::I64 ? 8u : 4u, 1u};
    return {repeatedTile("table_ref", {slots, 528}, std::min<int64_t>(rows, 32))};
}
}  // namespace mk::operators

MK_REGISTER_VEC_OP(dsa_masked_scatter, dsa_masked_scatter, 1,
                   DsaMaskedScatterTiling, defineDsaMaskedScatter, tileDsaMaskedScatter);
MK_REGISTER_VEC_OP_SRC(pack_scatter_dsa_fp8_rope0, dsa_masked_scatter, dsa_masked_scatter, 1,
                       DsaMaskedScatterTiling, definePackScatterRope0, tilePackScatterRope0);
