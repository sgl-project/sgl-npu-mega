// SPDX-License-Identifier: Apache-2.0
// Thin torch_npu OpCommand async task-queue bridge for DeepSeek-V4.1-Flash runtime helpers:
// - opcmd_moe_ffn_mb: eager prefill / native-fallback sym-288 MoE
// - opcmd_pa_assign_extend_uniform: out-of-graph 1-AIV extend cache-loc assignment
// - opcmd_drain_task_queue: flush CPU-side TaskQueue before BladeRT GraphUnit.run()
#include <acl/acl_base.h>
#include <acl/acl_rt.h>
#include <array>
#include <cstdint>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace {

inline aclrtStream capture_current_stream() {
    aclrtStream s = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(s)) {
        aclrtUseStreamResInCurrentThread(s);
    }
    return s;
}

template <typename Fn>
inline int enqueue_opcmd(const char* name, aclrtStream s, Fn&& fn) {
    at_npu::native::OpCommand cmd;
    cmd.Name(name);
    cmd.SetCustomHandler([s, f = std::forward<Fn>(fn)]() mutable -> int {
        if (c10_npu::check_dequeue_need_use(s)) {
            aclrtUseStreamResInCurrentThread(s);
        }
        return f(s);
    });
    cmd.Run();
    return 0;
}

}  // namespace

extern "C" {

int opcmd_moe_ffn_mb(
    void* fn_ptr, void** ptrs26,
    uint32_t rows, uint32_t rank, uint32_t flags,
    float temp, float scale, float eps, float rms, void** wins8) {
    if (!fn_ptr || !ptrs26 || !wins8) return -1;
    using FnT = int (*)(void**, uint32_t, uint32_t, uint32_t, float, float, float, float, void**, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 27> p{};
    const size_t np = (flags & (1u << 4)) ? 27u : 26u;
    for (size_t i = 0; i < np; ++i) p[i] = ptrs26[i];
    std::array<void*, 8> w{};
    for (size_t i = 0; i < 8; ++i) w[i] = wins8[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd("dsv41_moe_mb", s, [fn, p, w, rows, rank, flags, temp, scale, eps, rms](aclrtStream st) mutable -> int {
        return fn(p.data(), rows, rank, flags, temp, scale, eps, rms, w.data(), st);
    });
}

int opcmd_pa_assign_extend_uniform(
    void* fn_ptr, void** ptrs7,
    uint32_t bs, uint32_t width, uint32_t pool_len, uint32_t anchor_stride, uint32_t dtype_flags) {
    if (!fn_ptr || !ptrs7) return -1;
    using FnT = int (*)(void**, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*);
    auto fn = reinterpret_cast<FnT>(fn_ptr);
    std::array<void*, 9> p{};
    const size_t np = (dtype_flags & (1u << 7)) ? 9u : 7u;
    for (size_t i = 0; i < np; ++i) p[i] = ptrs7[i];
    aclrtStream s = capture_current_stream();
    return enqueue_opcmd(
        "dsv41_assign_ext", s,
        [fn, p, bs, width, pool_len, anchor_stride, dtype_flags](aclrtStream st) mutable -> int {
            return fn(p.data(), bs, width, pool_len, anchor_stride, dtype_flags, st);
        });
}

int opcmd_drain_task_queue() {
    // Drain CPU-side torch_npu TaskQueue into the ACL stream without syncing the NPU device.
    (void)c10_npu::getCurrentNPUStream().stream(true);
    return 0;
}

}  // extern "C"
