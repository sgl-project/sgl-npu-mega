#pragma once
#include "blade.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mk::operators {
using namespace blade;

inline ShapeDimExpr CVal(int64_t v) { return ShapeDimExpr::constantValue(v); }

inline void AddRecyc(SchemaBuilder &op, const char *name,
                     std::initializer_list<ShapeDimExpr> shape, DType dtype)
{
    op.output(name).shape(shape).dtype(dtype).poolHint(MemoryPool::Recyclable);
}

inline void AddExtLike(SchemaBuilder &op, const char *outName, const char *inName, int rank)
{
    std::vector<ShapeDimExpr> s;
    s.reserve(static_cast<size_t>(rank));
    for (int i = 0; i < rank; ++i) {
        s.push_back(dim(inName, i));
    }
    op.output(outName).like(op.input(inName)).shape(s).poolHint(MemoryPool::External);
}

template<typename TileBuilderT>
inline void ReadsAll(TileBuilderT &tile, std::initializer_list<std::pair<const char *, int>> specs)
{
    const auto a = axismap::all();
    for (const auto &[name, rank] : specs) {
        switch (rank) {
            case 1: tile.reads(name, {a}); break;
            case 2: tile.reads(name, {a, a}); break;
            case 3: tile.reads(name, {a, a, a}); break;
            default: tile.reads(name, {a, a, a, a}); break;
        }
    }
}

inline void AddDualMxOutputs(SchemaBuilder &op, ShapeDimExpr rows, ShapeDimExpr width,
                             std::initializer_list<std::pair<const char *, int>> reads)
{
    const auto groups = width / 32;
    AddRecyc(op, "norm_bf16", {rows, width}, DType::BF16);
    for (auto name : {"shared", "routed"}) AddRecyc(op, name, {rows, width}, DType::FP8_E4M3);
    for (auto name : {"shared_scale", "routed_scale"}) AddRecyc(op, name, {rows, groups}, DType::FP8_E8M0);
    for (auto name : {"norm_bf16", "shared", "shared_scale", "routed", "routed_scale"}) {
        auto tile = op.outputTile(name).tileDims("row", "col");
        ReadsAll(tile, reads);
    }
}

inline std::vector<TileSize> DualMxTiles(int64_t rows, int64_t blocks, int64_t width)
{
    const int64_t groups = width / 32;
    return {repeatedTile("norm_bf16", {rows, width}, blocks),
            repeatedTile("shared", {rows, width}, blocks),
            repeatedTile("shared_scale", {rows, groups}, blocks),
            repeatedTile("routed", {rows, width}, blocks),
            repeatedTile("routed_scale", {rows, groups}, blocks)};
}
}  // namespace mk::operators

#define MK_REGISTER_VEC_OP_SRC(op_name, dir_name, src_name, num_out, tiling_t, def_fn, tile_fn) \
    MK_DECLARE_OP(op_name, num_out);                                                            \
    MK_DEFINE_OP(op_name, mk::operators::tiling_t,                                              \
                 mk::operators::def_fn, mk::operators::tile_fn,                                 \
                 {#op_name, #op_name,                                                           \
                  "./operators/" #dir_name "/op_kernel/" #src_name ".cpp",                      \
                  blade::TileOpTypeVector})

#define MK_REGISTER_VEC_OP(op_name, dir_name, num_out, tiling_t, def_fn, tile_fn) \
    MK_REGISTER_VEC_OP_SRC(op_name, dir_name, op_name, num_out, tiling_t, def_fn, tile_fn)

#define MK_REGISTER_CUBE_OP(op_name, dir_name, num_out, tiling_t, def_fn, tile_fn) \
    MK_DECLARE_OP(op_name, num_out);                                               \
    MK_DEFINE_OP(op_name, mk::operators::tiling_t,                                 \
                 mk::operators::def_fn, mk::operators::tile_fn,                    \
                 {#op_name, #op_name,                                              \
                  "./operators/" #dir_name "/op_kernel/" #op_name ".cpp",          \
                  blade::TileOpTypeCube})

#define MK_REGISTER_MIX_OP_SRC(op_name, dir_name, src_name, num_out, tiling_t, def_fn, tile_fn) \
    MK_DECLARE_OP(op_name, num_out);                                              \
    MK_DEFINE_OP(op_name, mk::operators::tiling_t,                                \
                 mk::operators::def_fn, mk::operators::tile_fn,                   \
                 {#op_name, #op_name,                                             \
                  "./operators/" #dir_name "/op_kernel/" #src_name ".cpp",         \
                  blade::TileOpTypeMix})

#define MK_REGISTER_MIX_OP(op_name, dir_name, num_out, tiling_t, def_fn, tile_fn) \
    MK_REGISTER_MIX_OP_SRC(op_name, dir_name, op_name, num_out, tiling_t, def_fn, tile_fn)
