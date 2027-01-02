#include "common/register_macros.h"
#include "dual_branch_rms_mx_fp8_kv_scatter/register/op_host/dual_branch.h"

namespace mk::operators {

SchemaBuilder DefineDualBranch()
{
    auto op = schemaBuilder("dual_branch_rms_mx_fp8_kv_scatter")
        .inputs("x", "q_weight", "kv_weight", "table", "slots", "mask")
        .outputs("norm", "payload", "scales", "table_ref");
    const auto rows = dim("x", 0), width = dim("q_weight", 0);
    AddRecyc(op, "norm", {rows, width}, DType::BF16);
    AddRecyc(op, "payload", {rows, width}, DType::FP8_E4M3);
    AddRecyc(op, "scales", {rows, width / 32}, DType::FP8_E8M0);
    for (auto name : {"norm", "payload", "scales"}) {
        auto tile = op.outputTile(name).tileDims("row", "col");
        ReadsAll(tile, {{"x", 2}, {"q_weight", 1}});
    }
    AddExtLike(op, "table_ref", "table", 2);
    auto tile = op.outputTile("table_ref").tileDims("slot", "col");
    ReadsAll(tile, {{"x", 2}, {"kv_weight", 1}, {"table", 2}, {"slots", 1}, {"mask", 1}});
    return op;
}

std::vector<TileSize> TileDualBranch(const OpTilingContext &ctx, DualBranchParams &data)
{
    const auto &in = ctx.inputs;
    if (in.size() != 6 || in[0].shape.size() != 2 || in[1].shape.size() != 1 || in[2].shape.size() != 1 ||
        in[3].shape.size() != 2 || in[4].shape.size() != 1 || in[5].shape.size() != 1) {
        throw std::runtime_error("dual_branch_rms_mx_fp8_kv_scatter input rank mismatch");
    }
    const int64_t rows = in[0].shape[0], slots = in[3].shape[0];
    // Slot buffer holds up to 128 rows in UB (covering multi-step verification up to STEPS=7).
    if (rows < 1 || rows > 128) throw std::runtime_error("dual_branch_rms_mx_fp8_kv_scatter rows out of range");
    const int64_t blocks = ctx.attrs.get<int64_t>("blocks", 0);
    const bool blocksOk = rows <= 8 ? (blocks == rows * 5) : (blocks >= 8 && blocks <= 64);
    data.qEps = static_cast<float>(ctx.attrs.get<double>("q_eps", 0));
    data.kvEps = static_cast<float>(ctx.attrs.get<double>("kv_eps", 0));
    if (!blocksOk || in[0].shape[1] != 2048 || in[1].shape[0] != 1536 || in[2].shape[0] != 512 ||
        slots < 1 || slots > UINT32_MAX || in[3].shape[1] != 528 || in[4].shape[0] != rows || in[5].shape[0] != rows ||
        in[0].dtype != DType::BF16 || in[1].dtype != DType::BF16 || in[2].dtype != DType::BF16 ||
        in[3].dtype != DType::FP8_E4M3 || (in[4].dtype != DType::I32 && in[4].dtype != DType::I64) ||
        in[5].dtype != DType::U8 ||
        !std::isnormal(data.qEps) || data.qEps <= 0 || !std::isnormal(data.kvEps) || data.kvEps <= 0) {
        throw std::runtime_error("dual_branch_rms_mx_fp8_kv_scatter invalid input shape, dtype, norm params, or blocks");
    }
    data.scatter = {uint32_t(rows), uint32_t(slots), 528u, in[4].dtype == DType::I64 ? 8u : 4u, 1u};
    return {repeatedTile("norm", {rows, 1536}, blocks), repeatedTile("payload", {rows, 1536}, blocks),
            repeatedTile("scales", {rows, 48}, blocks), repeatedTile("table_ref", {slots, 528}, blocks)};
}
}  // namespace mk::operators

MK_REGISTER_VEC_OP(dual_branch_rms_mx_fp8_kv_scatter, dual_branch_rms_mx_fp8_kv_scatter, 4,
                   DualBranchParams, DefineDualBranch, TileDualBranch);
