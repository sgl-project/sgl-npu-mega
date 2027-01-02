#pragma once

#include "mx_quant.h"

// mHC Pre4/Full 部分和二分树形归约与 h_pre[0..3] 计算原语（供 mhc_sinkhorn 与 P2P 尾融合核共享，0-ULP 同源）。
namespace mk::operators::mhc_reduce {

using namespace AscendC;
using namespace MxQuant;

// 编译期特化树形归约：ProjBlocks (16/32/64) × Stride (8/32) -> part[0..Stride-1]，跨 __simd_vf__ 边界零运行时循环膨胀。
template <uint32_t ProjBlocks, uint32_t Stride>
__simd_callee__ inline void ReducePartialsStatic(__ubuf__ float *part)
{
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (uint32_t step = ProjBlocks >> 1; step >= 1u; step >>= 1) {
        const uint32_t elems = step * Stride;
        if constexpr (ProjBlocks * Stride <= 128u) {
            if (elems >= 64u) {
                F a, b;
                Reg::LoadAlign(a, part);
                Reg::LoadAlign(b, part + 64u);
                Reg::Add(a, a, b, all);
                Reg::StoreAlign(part, a, all);
            } else {
                uint32_t c = elems;
                auto m = Reg::UpdateMask<float>(c);
                F a, b;
                Reg::LoadAlign(a, part);
                Reg::LoadAlign(b, part + elems);
                Reg::Add(a, a, b, m);
                Reg::StoreAlign(part, a, m);
            }
        } else {
            if (elems >= 64u) {
                for (uint32_t off = 0; off < elems; off += 64u) {
                    F a, b;
                    Reg::LoadAlign(a, part + off);
                    Reg::LoadAlign(b, part + elems + off);
                    Reg::Add(a, a, b, all);
                    Reg::StoreAlign(part + off, a, all);
                }
            } else {
                uint32_t c = elems;
                auto m = Reg::UpdateMask<float>(c);
                F a, b;
                Reg::LoadAlign(a, part);
                Reg::LoadAlign(b, part + elems);
                Reg::Add(a, a, b, m);
                Reg::StoreAlign(part, a, m);
            }
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
}

// 运行时步数版本（供 mhc_post_sinkhorn 旁路核处理动态 projBlocks=16/32/64）。
__simd_callee__ inline void ReducePartials(__ubuf__ float *part, uint32_t projBlocks, uint32_t stride = 32u)
{
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (uint32_t step = projBlocks >> 1; step >= 1u; step >>= 1) {
        const uint32_t elems = step * stride;
        if (elems >= 64u) {
            for (uint32_t off = 0; off < elems; off += 64u) {
                F a, b;
                Reg::LoadAlign(a, part + off);
                Reg::LoadAlign(b, part + elems + off);
                Reg::Add(a, a, b, all);
                Reg::StoreAlign(part + off, a, all);
            }
        } else {
            uint32_t c = elems;
            auto m = Reg::UpdateMask<float>(c);
            F a, b;
            Reg::LoadAlign(a, part);
            Reg::LoadAlign(b, part + elems);
            Reg::Add(a, a, b, m);
            Reg::StoreAlign(part, a, m);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
}

// 计算 h_pre[0..3] = sigmoid(proj[0..3] * invRms * alpha[0] + bias[0..3]) + hcEps（编译期特化版，供热路径零开销调用）。
template <uint32_t ProjBlocks, uint32_t PartWidth>
__simd_vf__ inline void ReducePreOnly(__ubuf__ float *part, __ubuf__ float *bias, __ubuf__ float *preOut,
                                      float a0, float normEps, float hcEps)
{
    ReducePartialsStatic<ProjBlocks, PartWidth>(part);
    uint32_t c4 = 4u;
    auto m4 = Reg::UpdateMask<float>(c4);
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();

    F var, inv, proj, bVec, sig, one;
    Reg::Duplicate(one, 1.0f);
    constexpr uint32_t kSqOff = (PartWidth == 8u) ? 4u : 24u;
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(var, part + kSqOff);
    InverseRms<16384>(inv, var, normEps, all);
    Reg::LoadAlign(proj, part);
    Reg::LoadAlign(bVec, bias);
    Reg::Mul(proj, proj, inv, m4);
    Reg::Muls(proj, proj, a0, m4);
    Reg::Add(proj, proj, bVec, m4);
    Reg::Muls(sig, proj, -1.0f, m4);
    Reg::Exp(sig, sig, m4);
    Reg::Adds(sig, sig, 1.0f, m4);
    Reg::Div(sig, one, sig, m4);
    Reg::Adds(sig, sig, hcEps, m4);
    Reg::StoreAlign(preOut, sig, m4);
}

// 运行时分发版（供 mhc_sinkhorn_rms_norm 动态 projBlocks/partWidth 使用）。
__simd_vf__ inline void ReducePreOnlyRuntime(__ubuf__ float *part, __ubuf__ float *bias, __ubuf__ float *preOut,
                                             uint32_t projBlocks, uint32_t partWidth, float a0, float normEps, float hcEps)
{
    ReducePartials(part, projBlocks, partWidth);
    uint32_t c4 = 4u;
    auto m4 = Reg::UpdateMask<float>(c4);
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();

    F var, inv, proj, bVec, sig, one;
    Reg::Duplicate(one, 1.0f);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(var, part + (partWidth == 8u ? 4u : 24u));
    InverseRms<16384>(inv, var, normEps, all);
    Reg::LoadAlign(proj, part);
    Reg::LoadAlign(bVec, bias);
    Reg::Mul(proj, proj, inv, m4);
    Reg::Muls(proj, proj, a0, m4);
    Reg::Add(proj, proj, bVec, m4);
    Reg::Muls(sig, proj, -1.0f, m4);
    Reg::Exp(sig, sig, m4);
    Reg::Adds(sig, sig, 1.0f, m4);
    Reg::Div(sig, one, sig, m4);
    Reg::Adds(sig, sig, hcEps, m4);
    Reg::StoreAlign(preOut, sig, m4);
}

}  // namespace mk::operators::mhc_reduce
