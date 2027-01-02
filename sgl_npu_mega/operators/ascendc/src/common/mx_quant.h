#pragma once
#include "kernel_operator.h"

namespace MxQuant {
using namespace AscendC;
using BF = bfloat16_t;
using B = Reg::RegTensor<BF>;
using U = Reg::RegTensor<uint16_t>;
using F = Reg::RegTensor<float>;
constexpr Reg::CastTrait Even = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                 Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr Reg::CastTrait Odd = {Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN,
                                Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr Reg::CastTrait ToFp8 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                  Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr Reg::CastTrait ToBF = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                 Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// Match native quantization kernels: clear CTRL[60] in addition to cast SAT.
// Algorithm 0 finite peaks can scale up to 510; unsaturating casts above 464 produce NaN.
constexpr uint32_t kOverflowBit = 60;

__aicore__ inline int64_t EnableMxSaturation()
{
    const int64_t previous = AscendC::GetCtrlSpr<kOverflowBit, kOverflowBit>();
    AscendC::SetCtrlSpr<kOverflowBit, kOverflowBit>(0);
    return previous;
}

__aicore__ inline void RestoreMxOverflow(int64_t previous)
{
    // Caller has drained all pipelines on this core; restore prior mode to avoid affecting later nodes.
    AscendC::SetCtrlSpr<kOverflowBit, kOverflowBit>(previous);
}

// Take abs-max across even/odd columns and reduce per 32-byte block (8 groups of 32 elements).
__simd_callee__ inline void Groups(__ubuf__ BF *x, B &even, B &odd, U &peak)
{
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::DataCopy<BF, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(even, odd, x, 256);
    U absMask, a, b;
    Reg::Duplicate(absMask, uint16_t(0x7fff));
    Reg::And(a, reinterpret_cast<U &>(even), absMask, all);
    Reg::And(b, reinterpret_cast<U &>(odd), absMask, all);
    Reg::Max(peak, a, b, all);
    Reg::ReduceMaxWithDataBlock(peak, peak, all);
}

__simd_callee__ inline void Ocp(U &peak, U &scale, U &inverse)
{
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    U exponent, floor, inf, bias, nan, invalid;
    Reg::MaskReg special;
    Reg::Duplicate(inf, uint16_t(0x7f80));
    Reg::Duplicate(floor, uint16_t(0x0400));
    Reg::Duplicate(bias, uint16_t(0x7f00));
    Reg::Duplicate(nan, uint16_t(0x7f81));
    Reg::Duplicate(invalid, uint16_t(255));
    Reg::And(exponent, peak, inf, all);
    Reg::Compare<uint16_t, CMPMODE::EQ>(special, exponent, inf, all);
    Reg::Max(exponent, exponent, floor, all);
    Reg::Sub(exponent, exponent, floor, all);
    Reg::ShiftRights(scale, exponent, int16_t(7), all);
    Reg::Sub(inverse, bias, exponent, all);
    Reg::Select(scale, invalid, scale, special);
    Reg::Select(inverse, nan, inverse, special);
}

__simd_callee__ inline void Pack128(B &values, __ubuf__ uint8_t *q)
{
    auto full = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    F lo, hi;
    Reg::Cast<float, BF, Even>(lo, values, full);
    Reg::Cast<float, BF, Odd>(hi, values, full);
    Reg::Interleave(lo, hi, lo, hi);
    Reg::RegTensor<fp8_e4m3fn_t> a, b;
    Reg::Cast<fp8_e4m3fn_t, float, ToFp8>(a, lo, mask);
    Reg::Cast<fp8_e4m3fn_t, float, ToFp8>(b, hi, mask);
    Reg::StoreAlign<fp8_e4m3fn_t, Reg::StoreDist::DIST_PACK4_B32>(reinterpret_cast<__ubuf__ fp8_e4m3fn_t *>(q), a, mask);
    Reg::StoreAlign<fp8_e4m3fn_t, Reg::StoreDist::DIST_PACK4_B32>(reinterpret_cast<__ubuf__ fp8_e4m3fn_t *>(q + 64), b, mask);
}

__simd_callee__ inline void Emit(B &even, B &odd, U &scale, U &inverse,
                                 __ubuf__ uint8_t *q, __ubuf__ uint8_t *s)
{
    uint32_t count = 8;
    auto valid = Reg::UpdateMask<uint16_t>(count);
    Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_PACK_B16>(reinterpret_cast<__ubuf__ uint16_t *>(s), scale, valid);
    // Replicate the first 8 reciprocals across 16 even/odd pairs without extra scratch or WAR sync.
    U tmp, discard;
    Reg::Interleave(tmp, discard, inverse, inverse);
    Reg::Interleave(inverse, discard, tmp, tmp);
    Reg::Interleave(tmp, discard, inverse, inverse);
    Reg::Interleave(inverse, discard, tmp, tmp);
    auto full = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    B a, b;
    Reg::Mul(a, even, reinterpret_cast<B &>(inverse), full);
    Reg::Mul(b, odd, reinterpret_cast<B &>(inverse), full);
    Reg::Interleave(a, b, a, b);
    Pack128(a, q);
    Pack128(b, q + 128);
}

// Algorithm 1 computes ceil(log2(peak / 448)). Since 448 = 1.75 * 2^8, carry occurs when BF16 mantissa > 96.
// Operating on biased exponents and clamping to zero handles FP32 subnormal half-steps uniformly.
__simd_callee__ inline void CeilScale(U &peak, U &scale, U &inverse)
{
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    U adjusted, bias, floor, zero, nan, invalid;
    Reg::MaskReg special, empty;
    Reg::Duplicate(bias, uint16_t(0x7f00));
    Reg::Duplicate(floor, uint16_t(8));
    Reg::Duplicate(zero, uint16_t(0));
    Reg::Duplicate(nan, uint16_t(0x7f81));
    Reg::Duplicate(invalid, uint16_t(255));
    Reg::Compares<uint16_t, CMPMODE::GE>(special, peak, 0x7f80, all);
    Reg::Compares<uint16_t, CMPMODE::EQ>(empty, peak, 0, all);
    Reg::Adds(adjusted, peak, uint16_t(31), all);
    Reg::ShiftRights(adjusted, adjusted, int16_t(7), all);
    Reg::Max(adjusted, adjusted, floor, all);
    Reg::Sub(scale, adjusted, floor, all);
    Reg::ShiftLefts(adjusted, scale, int16_t(7), all);
    Reg::Sub(inverse, bias, adjusted, all);
    Reg::Select(inverse, zero, inverse, empty);
    Reg::Select(inverse, nan, inverse, special);
    Reg::Select(scale, invalid, scale, special);
}

__simd_callee__ inline void DynamicMx0(__ubuf__ BF *x, __ubuf__ uint8_t *q0, __ubuf__ uint8_t *s0,
                                       B &even, B &odd, U &peak, U &scale, U &inverse)
{
    U zero;
    Groups(x, even, odd, peak);
    Ocp(peak, scale, inverse);
    // CANN dynamic algorithm 0 zeroes the reciprocal when the shared exponent is zero, unlike dedicated activation kernels.
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg empty;
    Reg::Duplicate(zero, uint16_t(0));
    Reg::Compare<uint16_t, CMPMODE::EQ>(empty, scale, zero, all);
    Reg::Select(inverse, zero, inverse, empty);
    Emit(even, odd, scale, inverse, q0, s0);
}

__simd_vf__ inline void Single(__ubuf__ BF *x, __ubuf__ uint8_t *q, __ubuf__ uint8_t *s, uint16_t chunks)
{
    for (uint16_t i = 0; i < chunks; ++i) {
        B even, odd;
        U peak, scale, inverse;
        DynamicMx0(x + i * 256, q + i * 256, s + i * 32, even, odd, peak, scale, inverse);
    }
}

__simd_vf__ inline void Dual(__ubuf__ BF *x, __ubuf__ uint8_t *q0, __ubuf__ uint8_t *s0,
                             __ubuf__ uint8_t *q1, __ubuf__ uint8_t *s1, uint16_t chunks)
{
    for (uint16_t i = 0; i < chunks; ++i) {
        B even, odd;
        U peak, scale, inverse;
        DynamicMx0(x + i * 256, q0 + i * 256, s0 + i * 32, even, odd, peak, scale, inverse);
        CeilScale(peak, scale, inverse);
        Emit(even, odd, scale, inverse, q1 + i * 256, s1 + i * 32);
    }
}

__simd_callee__ inline void LoadBF(F &out, __ubuf__ BF *src, Reg::MaskReg &all)
{
    B input;
    Reg::LoadAlign<BF, Reg::LoadDist::DIST_UNPACK_B16>(input, src);
    Reg::Cast<float, BF, Even>(out, input, all);
}

// Preserve CANN 9.2 rsqrt refinement order; fused multiply-add must round only once.
template<uint32_t Width>
__simd_callee__ inline void InverseRms(F &inv, F &var, float eps, Reg::MaskReg &all)
{
    F one, halfValue, correction, r, y, s, t, zero, infinity;
    Reg::MaskReg special;
    Reg::Duplicate(one, 1.0f);
    Reg::Duplicate(halfValue, 0.5f);
    Reg::Duplicate(correction, 1.5f);
    Reg::Duplicate(s, 1.0f);
    Reg::Duplicate(zero, 0.0f);
    Reg::Duplicate(infinity, __builtin_inff());
    Reg::Muls(var, var, 1.0f / static_cast<float>(Width), all);
    Reg::Adds(var, var, eps, all);
    Reg::Div(r, one, var, all);
    Reg::Sqrt(y, r, all);
    Reg::Muls(t, var, -0.5f, all);
    Reg::Mul(t, t, y, all);
    Reg::Mula(correction, t, y, all);
    Reg::Mul(inv, y, correction, all);
    Reg::Muls(t, var, -1.0f, all);
    Reg::Mula(s, t, r, all);
    Reg::Muls(t, inv, -1.0f, all);
    Reg::Mula(r, t, inv, all);
    Reg::Mula(s, var, r, all);
    Reg::Mul(s, s, inv, all);
    Reg::Mula(inv, s, halfValue, all);
    Reg::Compare<float, CMPMODE::EQ>(special, var, infinity, all);
    Reg::Select(inv, zero, inv, special);
    Reg::Compare<float, CMPMODE::EQ>(special, var, zero, all);
    Reg::Select(inv, infinity, inv, special);
}

template<uint32_t Width>
__simd_vf__ inline void Normalize(__ubuf__ BF *x, __ubuf__ BF *weight, __ubuf__ float *partial,
                                  __ubuf__ BF *norm, uint32_t col, uint16_t vectors, float eps)
{
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    auto first = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    F a, b, sum, var, inv;
    // CANN folds at the largest power of two strictly less than Width; for 1536 cols only the first 8 vectors pair.
    static_assert(Width == 512 || Width == 1536 || Width == 4096);
    constexpr uint32_t fold = Width == 512 ? 256 : (Width == 4096 ? 2048 : 1024);
    constexpr uint16_t paired = (Width - fold) / 64;
    for (uint16_t i = 0; i < paired; ++i) {
        LoadBF(a, x + i * 64, all);
        LoadBF(b, x + fold + i * 64, all);
        Reg::Mul(a, a, a, all);
        Reg::Mul(b, b, b, all);
        Reg::Add(a, a, b, all);
        Reg::ReduceSum(sum, a, all);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(partial + i, sum, first);
    }
    if constexpr (Width == 1536) {
        for (uint16_t i = paired; i < fold / 64; ++i) {
            LoadBF(a, x + i * 64, all);
            Reg::Mul(a, a, a, all);
            Reg::ReduceSum(sum, a, all);
            Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(partial + i, sum, first);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    uint32_t count = fold / 64;
    auto active = Reg::UpdateMask<float>(count);
    Reg::LoadAlign(a, partial);
    Reg::ReduceSum(sum, a, active);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(partial + 32, sum, first);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(var, partial + 32);
    InverseRms<Width>(inv, var, eps, all);
    for (uint16_t i = 0; i < vectors; ++i) {
        B rounded;
        LoadBF(a, x + col + i * 64, all);
        LoadBF(b, weight + i * 64, all);
        Reg::Mul(a, a, inv, all);
        Reg::Mul(a, a, b, all);
        Reg::Cast<BF, float, ToBF>(rounded, a, all);
        Reg::StoreAlign<BF, Reg::StoreDist::DIST_PACK_B32>(norm + i * 64, rounded, all);
    }
    if constexpr (Width == 1536) {
        // Quantization reads 256 cols per chunk; 192/384-col tails need up to 128 zero-padded cols in local UB.
        auto full = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
        U zero;
        Reg::Duplicate(zero, uint16_t(0));
        Reg::StoreAlign(reinterpret_cast<__ubuf__ uint16_t *>(norm + vectors * 64), zero, full);
    }
}
}
