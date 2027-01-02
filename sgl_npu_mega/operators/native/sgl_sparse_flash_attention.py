"""A5 RoPE0 FP8 static graph contract.

Note: This module includes a temporary compatibility bridge over an isolated copy of
installed ``sgl_kernel_npu`` sources to restore arch35 ``SparseFlashAttentionKernelMla::FreeEvent()``
cleanup and fix stale CI build include paths without mutating the installed package.
Remove this text-patching bridge once upstream ``sgl_kernel_npu`` ships the equivalent fix.
"""

from functools import cache
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
import re
import tempfile

from bladert.graph.capture import UnsupportedNativeCapture

from ._helpers import a5_op

_TBE = Path("op_impl/ai_core/tbe")
_NAMESPACE = "sgl_kernel_npu_impl"
_DYNAMIC = _TBE / _NAMESPACE / "dynamic"
_SOURCE = _DYNAMIC / "attention/sparse_flash_attention/op_kernel"
_ENTRY = _SOURCE / "sparse_flash_attention.cpp"
_KERNEL_MLA = _SOURCE / "arch35/sparse_flash_attention_kernel_mla.h"
_CUBE_MLA = _SOURCE / "arch35/sparse_flash_attention_service_cube_mla.h"
_VECTOR_MLA = _SOURCE / "arch35/sparse_flash_attention_service_vector_mla.h"
_WRAPPER = _DYNAMIC / "sgl_sparse_flash_attention.py"
_FALLBACK_UTIL = _DYNAMIC / "attention/fused_quant_scatter_copy_sparse_flash_attention/op_kernel/arch35/util.h"
_QUERY = ("tokens", "heads", 512)
_KV = ("cache_pages", "page_size", 1, 528)


def _replace_once(source: str, target: str, replacement: str, label: str) -> str:
    if source.count(target) != 1:
        raise UnsupportedNativeCapture(f"Unsupported SglSparseFlashAttention {label}")
    return source.replace(target, replacement, 1)


def _apply_patches(source: str, sentinels: tuple[str, ...], patches: tuple[tuple[str, str, str], ...]) -> str:
    if all(token in source for token in sentinels):
        return source
    for target, replacement, label in patches:
        source = _replace_once(source, target, replacement, label)
    if not all(token in source for token in sentinels):
        raise UnsupportedNativeCapture("Incomplete SglSparseFlashAttention cleanup patch")
    return source


def _rewrite_wrapper_includes(source: str) -> str:
    # Official wheel TBE wrappers may contain stale CI build-host include paths; resolve common/ via PYF_PATH instead.
    pattern = re.compile(r"['\"]-I[^'\"]*sparse_flash_attention/op_kernel/common['\"]")
    replacement = '"-I" + os.path.join(PYF_PATH, "attention", "sparse_flash_attention", "op_kernel", "common")'
    return pattern.sub(replacement, source)


# The post4 wheel arch35 SFA omits CANN 9.2.0 FreeEvent() cleanup at the end of Process(),
# leaking CrossCore flags and HardEvents and deadlocking chained MIX ops in static graphs; patch it back here.
_MLA_PATCH_SPECS = (
    (_KERNEL_MLA, (
        "    FreeEvent();",
        "SparseFlashAttentionKernelMla<CubeBlockType, VecBlockType>::FreeEvent()",
        "bmm2Buffers.Get().WaitCrossCore();",
    ), (
        ("    __aicore__ inline void Process();",
         "    __aicore__ inline void Process();\n    __aicore__ inline void FreeEvent();",
         "kernel Process declaration"),
        ("    if (this->sharedParams.needInit) {\n        SyncAll<false>();\n    }\n\n    ProcessMainLoop();\n}",
         "    if (this->sharedParams.needInit) {\n        SyncAll<false>();\n    }\n\n    ProcessMainLoop();\n"
         "    FreeEvent();\n}\n\n"
         "template <typename CubeBlockType, typename VecBlockType>\n"
         "__aicore__ inline void SparseFlashAttentionKernelMla<CubeBlockType, VecBlockType>::FreeEvent()\n{\n"
         "    if ASCEND_IS_AIC {\n        cubeBlock.UninitLocalBuffer();\n"
         "        bmm1Buffers.Get().WaitCrossCore();\n        bmm1Buffers.Get().WaitCrossCore();\n"
         "        bmm2Buffers.Get().WaitCrossCore();\n    }\n"
         "    if ASCEND_IS_AIV {\n        vecBlock.UninitLocalBuffer();\n    }\n}",
         "kernel Process body"),
    )),
    (_CUBE_MLA, (
        "SFAMatmulService<TEMPLATE_ARGS>::UninitLocalBuffer()",
        "ReleaseEventID<HardEvent::MTE1_MTE2>(mte2ToMte1Id[2]);",
        "void UninitLocalBuffer() {}",
    ), (
        ("    __aicore__ inline void InitCubeInput(__gm__ uint8_t *key, __gm__ uint8_t *keyRope, __gm__ uint8_t *sparseIndices,\n"
         "                                         __gm__ uint8_t *blockTable, __gm__ uint8_t *actualSeqLengthsQ,\n"
         "                                         const ConstInfo &constInfo);",
         "    __aicore__ inline void InitCubeInput(__gm__ uint8_t *key, __gm__ uint8_t *keyRope, __gm__ uint8_t *sparseIndices,\n"
         "                                         __gm__ uint8_t *blockTable, __gm__ uint8_t *actualSeqLengthsQ,\n"
         "                                         const ConstInfo &constInfo);\n    __aicore__ inline void UninitLocalBuffer();",
         "cube UninitLocalBuffer declaration"),
        ("    mmL0BBuffers.Init(l0bBufferManager, BUFFER_SIZE_32K);\n    mmL0CBuffers.Init(l0cBufferManager, BUFFER_SIZE_128K);\n}",
         "    mmL0BBuffers.Init(l0bBufferManager, BUFFER_SIZE_32K);\n    mmL0CBuffers.Init(l0cBufferManager, BUFFER_SIZE_128K);\n}\n\n"
         "TEMPLATES_DEF_NO_DEFAULT\n__aicore__ inline void SFAMatmulService<TEMPLATE_ARGS>::UninitLocalBuffer()\n{\n"
         "    if ASCEND_IS_AIC {\n        l1QBuffers.Get().UnInit();\n"
         "        mmL0ABuffers.GetPre().UnInit();\n        mmL0ABuffers.Get().UnInit();\n"
         "        mmL0BBuffers.GetPre().UnInit();\n        mmL0BBuffers.Get().UnInit();\n"
         "        mmL0CBuffers.GetPre().UnInit();\n        mmL0CBuffers.Get().UnInit();\n"
         "        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE1>(mte1ToMte2Id[0]);\n"
         "        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE1>(mte1ToMte2Id[1]);\n"
         "        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE1>(mte1ToMte2Id[2]);\n"
         "        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(mte2ToMte1Id[0]);\n"
         "        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(mte2ToMte1Id[1]);\n"
         "        GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_MTE2>(mte2ToMte1Id[2]);\n    }\n}",
         "cube InitLocalBuffer body"),
        ("    __aicore__ inline SFAMatmulServiceDummy(){};",
         "    __aicore__ inline SFAMatmulServiceDummy(){};\n    __aicore__ inline void UninitLocalBuffer() {}",
         "cube dummy UninitLocalBuffer"),
    )),
    (_VECTOR_MLA, (
        "SFAVectorService<TEMPLATE_ARGS>::UninitLocalBuffer()",
        "ReleaseEventID<HardEvent::V_MTE3>(packedVToMte3);",
        "void UninitLocalBuffer() {}",
    ), (
        ("    __aicore__ inline void InitLocalBuffer(TPipe *pipe, ConstInfo &constInfo);",
         "    __aicore__ inline void InitLocalBuffer(TPipe *pipe, ConstInfo &constInfo);\n    __aicore__ inline void UninitLocalBuffer();",
         "vector UninitLocalBuffer declaration"),
        ("    mte2ToMte3[0] = GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE3>();\n"
         "    mte2ToMte3[1] = GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE3>();\n}",
         "    mte2ToMte3[0] = GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE3>();\n"
         "    mte2ToMte3[1] = GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE3>();\n}\n\n"
         "TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void SFAVectorService<TEMPLATE_ARGS>::UninitLocalBuffer()\n{\n"
         "    if ASCEND_IS_AIV {\n        WaitFlag<HardEvent::MTE3_V>(mte3ToVAttnOutId);\n"
         "        WaitFlag<HardEvent::MTE3_V>(mte3ToVLseOutId);\n"
         "        WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2[0]);\n"
         "        WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2[1]);\n"
         "        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(mte3ToVAttnOutId);\n"
         "        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(mte3ToVLseOutId);\n"
         "        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(mte3ToMte2[0]);\n"
         "        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(mte3ToMte2[1]);\n"
         "        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(vToMte3AttnOutId);\n"
         "        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(vToMte3LseOutId);\n"
         "        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE3>(mte2ToMte3[0]);\n"
         "        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE3>(mte2ToMte3[1]);\n"
         "        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(mte2ToV);\n"
         "        if constexpr (kPackedKv) {\n"
         "            GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(packedVToMte3);\n        }\n    }\n}",
         "vector InitLocalBuffer body"),
        ("    __aicore__ inline void InitLocalBuffer(TPipe *pipe, ConstInfo &constInfo) {}",
         "    __aicore__ inline void InitLocalBuffer(TPipe *pipe, ConstInfo &constInfo) {}\n"
         "    __aicore__ inline void UninitLocalBuffer() {}",
         "vector dummy UninitLocalBuffer"),
    )),
)


def _static_entry(source):
    # Blade's GM adapter only supports pure vector kernels. Under MIX static compilation GM tiling may be null,
    # so pass the struct already unpacked by GET_TILING_DATA at entry directly to the vector path.
    begin = "tilingdataClass tiling_data_in;"
    end = "const tilingdataClass *__restrict tilingData = &tiling_data_in;"
    signature = "GM_ADDR workspace, GM_ADDR tiling)"
    call = "attentionOut, softmaxMax, softmaxSum, workspace, tiling)"
    if (
        source.count(begin) != 1 or source.count(end) != 1 or source.count(signature) != 2
        or source.count(call) != 1 or source.count("GET_TILING_DATA(tilingData, tiling);") != 1
        or source.count("tiling_data_gm") != 2 or source.index(begin) >= source.index(end)
    ):
        raise UnsupportedNativeCapture("Unsupported SglSparseFlashAttention tiling ABI")
    source = source[:source.index(begin)] + source[source.index(end) + len(end):]
    source = source.replace(signature, signature[:-1] + ", const SparseFlashAttentionTilingDataMla *tilingData)", 1)
    return source.replace(call, call[:-1] + ", &tilingData)")


def _static_vendor(vendor, cache_root):
    # Stage patched copies only under the plugin build cache, keyed by source content for concurrent TP initialization.
    roots = (_SOURCE, _TBE / "config", _TBE / "op_tiling", Path("op_proto"))
    files = {p.relative_to(vendor) for root in roots for p in (vendor / root).rglob("*") if p.is_file()}
    files.add(_WRAPPER)
    if not {_ENTRY, _KERNEL_MLA, _CUBE_MLA, _VECTOR_MLA,
            _SOURCE / "sparse_flash_attention_tiling_data.h", _SOURCE / "sparse_flash_attention_template_tiling_key.h"} <= files:
        raise UnsupportedNativeCapture("Missing SglSparseFlashAttention sources")
    header = (vendor / _KERNEL_MLA).read_text()
    if header.count("gmTiling") != 2 or "kSfaPackedKvNoRopeBytes" not in (vendor / _SOURCE / "sparse_flash_attention_tiling_data.h").read_text():
        raise UnsupportedNativeCapture("Unsupported SglSparseFlashAttention arch35 implementation")
    payload = {p: (vendor / p).read_bytes() for p in sorted(files)}
    payload[_ENTRY] = _static_entry(payload[_ENTRY].decode()).encode()
    for path, sentinels, patches in _MLA_PATCH_SPECS:
        payload[path] = _apply_patches(payload[path].decode(), sentinels, patches).encode()
    payload[_WRAPPER] = _rewrite_wrapper_includes(payload[_WRAPPER].decode()).encode()
    # The post4 wheel omits util.h under sparse_flash_attention/op_kernel/arch35; copy it from the sibling vendor op.
    arch35_util = _SOURCE / "arch35/util.h"
    if arch35_util not in payload and (vendor / _FALLBACK_UTIL).is_file():
        payload[arch35_util] = (vendor / _FALLBACK_UTIL).read_bytes()
    digest = sha256()
    for path, data in payload.items():
        digest.update(path.as_posix().encode())
        digest.update(sha256(data).digest())
    root = cache_root / "dsa_fp8_sfa" / digest.hexdigest()
    if not root.is_dir():
        root.parent.mkdir(parents=True, exist_ok=True)
        lock_path = root.parent / f".{digest.hexdigest()}.lock"
        with lock_path.open("a+") as lock_file:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            if not root.is_dir():
                with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
                    staging = Path(tmp) / "vendor"
                    for path, data in payload.items():
                        dest = staging / path
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(data)
                    try:
                        staging.rename(root)
                    except OSError:
                        if not root.is_dir():
                            raise
    return root, tuple(p.as_posix() for p in payload if _SOURCE in p.parents)


def _contract(vendor, tracked, *, return_softmax_lse: bool = False):
    # The post4 Torch adapter pads 64 zero columns for zero-width RoPE; K and V share the same byte view.
    outputs = [
        ["attention_out", "bfloat16", _QUERY],
        ["softmax_max", "float32", (1, "tokens", "heads") if return_softmax_lse else (0,)],
        ["softmax_sum", "float32", (1, "tokens", "heads") if return_softmax_lse else (0,)],
    ]
    spec = {
        "allow_sync_all": True, "workspace_count": 1,
        "omitted_optional_inputs": ("key_rope",),
        "fixed_attributes": {
            "sparse_block_size": 1, "layout_query": "TND", "layout_kv": "PA_BSND",
            "sparse_mode": 0, "pre_tokens": 2**63 - 1, "next_tokens": 2**63 - 1,
            "attention_mode": 2, "return_softmax_lse": bool(return_softmax_lse),
        },
        "inputs": [
            ["query", "bfloat16", _QUERY], ["key", "uint8", _KV], ["value", "uint8", _KV],
            ["sparse_indices", "int32", ("tokens", 1, "sparse_size")],
            ["block_table", "int32", ("batch", "page_slots")],
            ["actual_seq_lengths_query", "int32", ("batch",)],
            ["actual_seq_lengths_kv", "int32", ("batch",)],
            ["query_rope", "bfloat16", ("tokens", "heads", 64)],
        ],
        "input_layouts": {"query": ("ND", _QUERY), "key": ("ND", _KV), "value": ("ND", _KV)},
        "outputs": outputs,
    }
    if not return_softmax_lse:
        spec["empty_sdk_slots"] = ("softmax_max", "softmax_sum")
        spec["empty_torch_outputs"] = (1, 2)
    return a5_op("SglSparseFlashAttention", spec, coarse={"mix": "*"},
                 torch_attributes=("scale_value",), vendor_opp=(vendor, _NAMESPACE, tracked))


@cache
def sgl_sparse_flash_attention_fp8_rope0(*, return_softmax_lse: bool = False):
    from bladert.graph.compile.cache_paths import CACHE_ROOT

    package = find_spec("sgl_kernel_npu")
    if package is None or not package.origin:
        raise UnsupportedNativeCapture("SglSparseFlashAttention requires sgl-kernel-npu")
    vendor = Path(package.origin).parent / "_cann/vendors/sgl_kernel_npu"
    try:
        return _contract(*_static_vendor(vendor, CACHE_ROOT), return_softmax_lse=return_softmax_lse)
    except OSError as exc:
        raise UnsupportedNativeCapture(f"Cannot prepare static SglSparseFlashAttention: {exc}") from exc
