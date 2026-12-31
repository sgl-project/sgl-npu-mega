# Parent sgl-npu-mega build sets MK_SOURCE_DIR through find_package(megakernel),
# pointing at the installed bladert package.
if(NOT MK_SOURCE_DIR)
    message(FATAL_ERROR
        "MK_SOURCE_DIR is not set. Configure through the parent project, which "
        "calls find_package(megakernel) from the installed bladert wheel.")
endif()
if(NOT EXISTS "${MK_BLADE_ROOT}/runtime/include/pk_kernel.h")
    message(FATAL_ERROR
        "Blade payload not found at ${MK_SOURCE_DIR}. "
        "Install the bladert wheel for this platform.")
endif()
if(NOT MK_OUTPUT_DIR)
    get_filename_component(MK_OUTPUT_DIR
        "${CMAKE_CURRENT_LIST_DIR}/../../../output" ABSOLUTE)
endif()

if(NOT ARCH_PREFIX)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
        set(ARCH_PREFIX "aarch64-linux")
    else()
        set(ARCH_PREFIX "x86_64-linux")
    endif()
endif()

set(AICORE_ARCH "c310" CACHE STRING "AI Core architecture (A5 only)")
if(NOT AICORE_ARCH STREQUAL "c310")
    message(FATAL_ERROR "Handwritten AscendC operators support A5 (c310) only")
endif()

set(ASCENDC_RUNTIME_DIR "${MK_OUTPUT_DIR}/ascendc")
set(ASCENDC_KERNELS_DIR "${ASCENDC_RUNTIME_DIR}/kernels")
set(ASCENDC_FUSED_OPS_DIR "${ASCENDC_RUNTIME_DIR}/fused_ops")
file(MAKE_DIRECTORY ${ASCENDC_RUNTIME_DIR} ${ASCENDC_KERNELS_DIR} ${ASCENDC_FUSED_OPS_DIR})
set(CCEC ${ASCEND_TOOLKIT_HOME}/tools/bisheng_compiler/bin/ccec)
set(ASCEND_LD ${ASCEND_TOOLKIT_HOME}/tools/bisheng_compiler/bin/ld.lld)

option(BUILD_KERNELS "Recompile AscendC kernels with ccec" ON)
option(BUILD_BLOCKRT "Build the PyTorch ascendc_ops extension" ON)
option(BUILD_FUSED_OPS "Build AscendC fused operator shared libraries" ON)

set(MK_CCE_COMMON_INCLUDES
    -I${MK_BLADE_ROOT}/builder/include
    -I${MK_BLADE_ROOT}/runtime/include
    -I${MK_BLADE_ROOT}/runtime/src/inc/host
    -I${MK_BLADE_ROOT}/runtime/src/inc/device
    -I${MK_BLADE_ROOT}/runtime/src/inc/common
    -I${MK_BLADE_ROOT}/callbacks
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/acllib/include
    -I${ASCEND_TOOLKIT_HOME}
    -I${ASCEND_TOOLKIT_HOME}/include
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl
    -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface
    -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/pkg_inc/runtime/runtime
    -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include
    -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/aclnn/opdev
    -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/tikcpp/tikcfw
    -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/graph/
)

set(MK_CCE_COMMON_FLAGS
    -c -O2 -xcce -std=c++17 --cce-aicore-only -Wno-macro-redefined
)

set(_ALL_OPERATOR_INCLUDES "")
add_library(mk_operators STATIC)

function(mk_add_operator OP_NAME ARCH_KIND)
    if(ARCH_KIND STREQUAL "cube")
        set(KERNEL_ARCH "dav-c310-cube")
    elseif(ARCH_KIND STREQUAL "vec")
        set(KERNEL_ARCH "dav-c310-vec")
    elseif(ARCH_KIND STREQUAL "mix")
        set(KERNEL_ARCH "dav-c310")
    else()
        message(FATAL_ERROR "Unknown ARCH_KIND=${ARCH_KIND}, expected cube/vec/mix")
    endif()

    set(OP_BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/${OP_NAME}")
    set(OP_REGISTER_DIR "${OP_BASE_DIR}/register")
    set(OP_HOST_DIR "${OP_REGISTER_DIR}/op_host")
    set(OP_KERNEL_DIR "${OP_REGISTER_DIR}/op_kernel")

    file(GLOB TILING_SRCS CONFIGURE_DEPENDS "${OP_HOST_DIR}/*tiling*.cpp")
    target_sources(mk_operators PRIVATE "${OP_REGISTER_DIR}/register_${OP_NAME}.cpp" ${TILING_SRCS})

    list(APPEND _ALL_OPERATOR_INCLUDES ${OP_BASE_DIR} ${OP_REGISTER_DIR} ${OP_HOST_DIR} ${OP_KERNEL_DIR})
    set(_ALL_OPERATOR_INCLUDES "${_ALL_OPERATOR_INCLUDES}" PARENT_SCOPE)

    set(KERNEL_SRC "${OP_KERNEL_DIR}/${OP_NAME}.cpp")
    file(GLOB KERNEL_HEADERS
        "${OP_KERNEL_DIR}/*.hpp" "${OP_KERNEL_DIR}/*.h"
        "${OP_HOST_DIR}/*.hpp" "${OP_HOST_DIR}/*.h")
    set(KERNEL_TMP_OBJ "${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}/register/${OP_NAME}.tmp.o")
    set(KERNEL_OBJ "${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}/register/${OP_NAME}.o")

    if(BUILD_KERNELS)
        add_custom_command(
            OUTPUT ${KERNEL_OBJ}
            COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}/register"
            COMMAND ${CCEC} ${MK_CCE_COMMON_FLAGS} ${LIBMEGA_EXTRA_FLAGS}
                    --cce-aicore-arch=${KERNEL_ARCH} ${MK_CCE_COMMON_INCLUDES}
                    -o ${KERNEL_TMP_OBJ} ${KERNEL_SRC}
            COMMAND ${ASCEND_LD} -m aicorelinux -Ttext=0 -static -o ${KERNEL_OBJ} ${KERNEL_TMP_OBJ}
            DEPENDS ${KERNEL_SRC} ${KERNEL_HEADERS} ${MK_BLADE_ROOT}/runtime/include/pk_kernel.h
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            COMMENT "Building ${OP_NAME} kernel object"
            VERBATIM
        )
    else()
        set(KERNEL_OBJ "${ASCENDC_KERNELS_DIR}/${OP_NAME}.o")
        if(NOT EXISTS ${KERNEL_OBJ})
            message(FATAL_ERROR "Prebuilt kernel object not found: ${KERNEL_OBJ}")
        endif()
    endif()

    add_custom_target(build_${OP_NAME}_kernel ALL DEPENDS ${KERNEL_OBJ})
    set_property(GLOBAL APPEND PROPERTY BLOCKRT_KERNEL_DEPS build_${OP_NAME}_kernel)
    install(FILES ${KERNEL_OBJ} DESTINATION ${ASCENDC_KERNELS_DIR} RENAME ${OP_NAME}.o)
endfunction()

if(BUILD_KERNELS OR BUILD_FUSED_OPS)
    find_program(BISHENG_COMPILER bisheng
        HINTS
            "${ASCEND_TOOLKIT_HOME}/bin"
            "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/bin"
            "${ASCEND_TOOLKIT_HOME}/tools/bisheng_compiler/bin"
    )
    if(NOT BISHENG_COMPILER)
        message(FATAL_ERROR "bisheng compiler not found under ${ASCEND_TOOLKIT_HOME}")
    endif()

    set(MK_FUSED_COMMON_INCLUDES
        -I${CMAKE_CURRENT_SOURCE_DIR}/common
        -I${ASCEND_TOOLKIT_HOME}/include
        -I${ASCEND_TOOLKIT_HOME}/include/hccl
        -I${ASCEND_TOOLKIT_HOME}/include/ascendc
    )
    foreach(_inc_sub
        "asc/include" "asc"
        "${ARCH_PREFIX}/asc/include" "${ARCH_PREFIX}/asc" "${ARCH_PREFIX}/include"
    )
        if(EXISTS "${ASCEND_TOOLKIT_HOME}/${_inc_sub}")
            list(APPEND MK_FUSED_COMMON_INCLUDES "-I${ASCEND_TOOLKIT_HOME}/${_inc_sub}")
        endif()
    endforeach()
    file(GLOB MK_FUSED_COMMON_HEADERS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/common/*.h")
endif()

function(mk_add_native_asc_kernel KERNEL_NAME OP_DIR SRC_FILE)
    set(OP_BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/${OP_DIR}")
    set(OP_HOST_DIR "${OP_BASE_DIR}/op_host")
    set(OP_KERNEL_DIR "${OP_BASE_DIR}/op_kernel")
    set(KERNEL_SRC "${OP_KERNEL_DIR}/${SRC_FILE}")
    file(GLOB KERNEL_HEADERS
        "${OP_KERNEL_DIR}/*.hpp" "${OP_KERNEL_DIR}/*.h"
        "${OP_HOST_DIR}/*.hpp" "${OP_HOST_DIR}/*.h")
    set(KERNEL_TMP_OBJ "${CMAKE_CURRENT_BINARY_DIR}/${OP_DIR}/native/${KERNEL_NAME}.tmp.o")
    set(KERNEL_OBJ "${CMAKE_CURRENT_BINARY_DIR}/${OP_DIR}/native/${KERNEL_NAME}.o")

    if(BUILD_KERNELS)
        add_custom_command(
            OUTPUT ${KERNEL_OBJ}
            COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/${OP_DIR}/native"
            COMMAND ${BISHENG_COMPILER} --npu-arch=dav-3510 --cce-aicore-only -c -O3 -x asc
                    -std=c++17 -Wno-deprecated-declarations
                    ${MK_FUSED_COMMON_INCLUDES} -I${OP_HOST_DIR} -I${OP_KERNEL_DIR}
                    ${ARGN}
                    -o ${KERNEL_TMP_OBJ} ${KERNEL_SRC}
            COMMAND ${ASCEND_LD} -m aicorelinux -Ttext=0 -static -o ${KERNEL_OBJ} ${KERNEL_TMP_OBJ}
            DEPENDS ${KERNEL_SRC} ${KERNEL_HEADERS} ${MK_FUSED_COMMON_HEADERS}
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            COMMENT "Building ${KERNEL_NAME} BladeRT native ABI-4 kernel object"
            VERBATIM
        )
    else()
        set(KERNEL_OBJ "${ASCENDC_KERNELS_DIR}/${KERNEL_NAME}.o")
        if(NOT EXISTS ${KERNEL_OBJ})
            message(FATAL_ERROR "Prebuilt kernel object not found: ${KERNEL_OBJ}")
        endif()
    endif()

    add_custom_target(build_${KERNEL_NAME}_native_kernel ALL DEPENDS ${KERNEL_OBJ})
    install(FILES ${KERNEL_OBJ} DESTINATION ${ASCENDC_KERNELS_DIR} RENAME ${KERNEL_NAME}.o)
endfunction()

# Capture-only AscendC operators (registered via MK_DEFINE_OP in libmk_operators.a).
mk_add_operator(moe_init_routing vec)
mk_add_operator(pack_scatter_dsa_c8_kv vec)
mk_add_native_asc_kernel(dsv41_kv_compressor kv_compressor kv_compressor_native.cpp)
mk_add_native_asc_kernel(dsv41_quant_lightning_indexer        quant_lightning_indexer        quant_lightning_indexer_native.cpp)
mk_add_native_asc_kernel(dsv41_quant_sparse_lightning_indexer quant_sparse_lightning_indexer quant_sparse_lightning_indexer_native.cpp)
mk_add_native_asc_kernel(dsv41_sharded_embed_mte64 sharded_embed_comm sharded_embed_mte64_native.cpp)
mk_add_native_asc_kernel(dsv41_replay_meta_batch   pa_kv_bridge       replay_meta_batch_native.cpp)
mk_add_native_asc_kernel(dsv41_attn_normal_mb_hc        fused_pa_attn        attn_normal_mb_hc_native.cpp)
mk_add_native_asc_kernel(dsv41_target_attn_normal_mb    fused_pa_attn        target_attn_normal_mb_native.cpp)
mk_add_native_asc_kernel(dsv41_target_attn_normal_mb_hc fused_pa_attn        attn_normal_mb_hc_native.cpp -DDSV41_ATTN_TARGET=1)
mk_add_native_asc_kernel(dsv41_draft_moe_mb             fused_moe            moe_mb_native.cpp)
mk_add_native_asc_kernel(dsv41_target_moe_mb            fused_moe            moe_mb_native.cpp -DDSV41_MOE_TARGET=1)
mk_add_native_asc_kernel(dsv41_draft_tail_mx4_mb        dspark_draft_tail    dspark_draft_tail_native.cpp)
mk_add_native_asc_kernel(dsv41_engram_hash_gather       engram_hash_gather   engram_hash_gather_native.cpp)
mk_add_native_asc_kernel(dsv41_mhc_boundary             mhc_boundary         mhc_boundary_native.cpp)
mk_add_native_asc_kernel(dsv41_vocab_top1_mx4_mb        vocab_top1_head      vocab_top1_mx4_mb_native.cpp)
mk_add_native_asc_kernel(dsv41_dspark_seed_mx8_mb       dspark_seed_head     dspark_seed_mx8_mb_native.cpp)
mk_add_native_asc_kernel(dsv41_low_ratio_k_epilogue     low_ratio_k_epilogue low_ratio_k_epilogue_native.cpp)
mk_add_native_asc_kernel(dsv41_indexed_q_prologue_mb    fused_pa_attn        indexed_q_prologue_mb_native.cpp)
mk_add_native_asc_kernel(dsv41_verify_in_graph_meta     pa_kv_bridge         verify_in_graph_meta_native.cpp)
mk_add_native_asc_kernel(dsv41_dspark_static_epilogue   pa_kv_bridge         dspark_static_epilogue_native.cpp)
# BS=1 specialized BladeRT ABI-4 native kernels
mk_add_native_asc_kernel(dsv41_target_attn_hc_pa_ori_sb fused_pa_attn        target_attn_hc_pa_ori_sb_native.cpp)
mk_add_native_asc_kernel(dsv41_target_attn_pa_ori_sb    fused_pa_attn        target_attn_pa_ori_sb_native.cpp)
mk_add_native_asc_kernel(dsv41_indexed_q_prologue_sb    fused_pa_attn        indexed_q_prologue_sb_native.cpp)
mk_add_native_asc_kernel(dsv41_target_moe_sb            fused_moe            moe_sb_native.cpp -DV41_MTE_BLOCKS=16 -DV41_MTE_BANKS=2 -DV41_MTE_POLL_LIMIT=8388608)
mk_add_native_asc_kernel(dsv41_head_input               dspark_seed_head     head_input_native.cpp)
mk_add_native_asc_kernel(dsv41_draft_attn_sb            fused_pa_attn        draft_attn_sb_native.cpp)
mk_add_native_asc_kernel(dsv41_draft_ffn_sb             draft_ffn            draft_ffn_sb_native.cpp -DV41_MTE_BLOCKS=16 -DV41_MTE_BANKS=2 -DV41_MTE_POLL_LIMIT=8388608)
mk_add_native_asc_kernel(dsv41_draft_tail_sb            dspark_draft_tail    dspark_draft_tail_sb_native.cpp)

target_include_directories(mk_operators
    PUBLIC
        "${MK_BLADE_ROOT}/builder/include"
        "${MK_BLADE_ROOT}/runtime/include"
        "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include"
        "${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include/graph"
        "${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include"
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_BINARY_DIR}"
        ${_ALL_OPERATOR_INCLUDES}
)
target_compile_options(mk_operators PRIVATE ${LIBMEGA_EXTRA_FLAGS} -fPIC)
target_link_libraries(mk_operators PUBLIC bladert_builder)
set_target_properties(mk_operators PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${MK_OUTPUT_DIR}/lib"
    POSITION_INDEPENDENT_CODE ON
)

if(BUILD_BLOCKRT)
    add_library(ascendc_ops SHARED "${CMAKE_CURRENT_SOURCE_DIR}/registration.cpp")
    target_compile_definitions(ascendc_ops PRIVATE TORCH_EXTENSION_NAME=ascendc_ops)
    target_include_directories(ascendc_ops
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${MK_BLADE_ROOT}/builder/include
            ${MK_BLADE_ROOT}/runtime/include
            ${_ALL_OPERATOR_INCLUDES}
            ${TORCH_NPU_DIR}/include
            ${TORCH_INCLUDE_DIRS}
            ${PYBIND11_INCLUDE_DIR}
            ${Python3_INCLUDE_DIRS}
            ${ASCEND_TOOLKIT_HOME}/include
            ${ASCEND_TOOLKIT_HOME}/include/experiment/runtime
            ${ASCEND_TOOLKIT_HOME}/pkg_inc
            ${ASCEND_TOOLKIT_HOME}/pkg_inc/profiling
            ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/include
    )
    target_compile_options(ascendc_ops PRIVATE ${LIBMEGA_EXTRA_FLAGS} -fPIC)
    target_link_directories(ascendc_ops
        PRIVATE
            ${TORCH_NPU_LIB_DIR}
            ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/lib
            ${ASCEND_TOOLKIT_HOME}/lib64
            ${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/lib64
            ${Python3_LIBRARY_DIRS}
    )
    target_link_libraries(ascendc_ops
        PRIVATE
            -Wl,--whole-archive mk_operators -Wl,--no-whole-archive
            bladert_builder
            ${Python3_LIBRARIES}
            ascendcl runtime stdc++ pthread dl
            torch
            ${TORCH_DIR}/lib/libtorch_python.so
            ${TORCH_NPU_DIR}/lib/libtorch_npu.so
    )
    # $ORIGIN covers libraries next to this file; do not record host build RPATHs.
    set_target_properties(ascendc_ops PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${ASCENDC_RUNTIME_DIR}"
        OUTPUT_NAME "ascendc_ops"
        PREFIX ""
        SUFFIX ".so"
        BUILD_WITH_INSTALL_RPATH TRUE
        INSTALL_RPATH "$ORIGIN"
        INSTALL_RPATH_USE_LINK_PATH FALSE
    )
    get_property(_kernel_deps GLOBAL PROPERTY BLOCKRT_KERNEL_DEPS)
    foreach(dep ${_kernel_deps})
        add_dependencies(ascendc_ops ${dep})
    endforeach()
    install(TARGETS ascendc_ops
        LIBRARY DESTINATION ${ASCENDC_RUNTIME_DIR}
        RUNTIME DESTINATION ${ASCENDC_RUNTIME_DIR}
    )
endif()

if(BUILD_FUSED_OPS)
    set(MK_FUSED_COMMON_FLAGS
        -x asc -std=c++17 -O3 -fomit-frame-pointer -fno-exceptions -fno-math-errno
        -fPIC -shared --npu-arch=dav-3510 -DASCENDC_DUMP=0
    )
    set(MK_FUSED_MTE_FLAGS
        -DV41_MTE_BLOCKS=16 -DV41_MTE_BANKS=2 -DV41_MTE_POLL_LIMIT=8388608
    )
    set(MK_FUSED_ACL_LIBS -L${ASCEND_TOOLKIT_HOME}/lib64 -lascendcl)
    set(MK_FUSED_HCCL_LIBS -L${ASCEND_TOOLKIT_HOME}/lib64 -lhccl -lascendcl)
    if(EXISTS "${ASCEND_TOOLKIT_HOME}/lib64/libhcomm.so")
        list(APPEND MK_FUSED_HCCL_LIBS -lhcomm)
    endif()
    if(EXISTS "${ASCEND_TOOLKIT_HOME}/lib64/libc_sec.so")
        list(APPEND MK_FUSED_HCCL_LIBS -lc_sec)
    endif()

    function(mk_add_fused_operator LIB_NAME OP_DIR SRC_STEM)
        cmake_parse_arguments(ARG "USE_MTE;USE_HCCL" "" "" ${ARGN})
        set(OP_HOST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/${OP_DIR}/op_host")
        set(OP_KERNEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/${OP_DIR}/op_kernel")
        set(HOST_SRC "${OP_HOST_DIR}/${SRC_STEM}_host.cpp")
        set(TILING_HDR "${OP_HOST_DIR}/${SRC_STEM}_tiling.h")
        set(KERNEL_HDR "${OP_KERNEL_DIR}/${SRC_STEM}_kernel.h")

        set(EXTRA_FLAGS "")
        if(ARG_USE_MTE)
            list(APPEND EXTRA_FLAGS ${MK_FUSED_MTE_FLAGS})
        endif()
        if(ARG_USE_HCCL)
            set(LINK_LIBS ${MK_FUSED_HCCL_LIBS})
        else()
            set(LINK_LIBS ${MK_FUSED_ACL_LIBS})
        endif()

        set(FUSED_DEPS ${HOST_SRC} ${KERNEL_HDR} ${MK_FUSED_COMMON_HEADERS})
        if(EXISTS "${TILING_HDR}")
            list(APPEND FUSED_DEPS ${TILING_HDR})
        endif()
        set(OUT_SO "${CMAKE_CURRENT_BINARY_DIR}/fused_ops/lib${LIB_NAME}.so")
        add_custom_command(
            OUTPUT ${OUT_SO}
            COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/fused_ops"
            COMMAND ${BISHENG_COMPILER} ${MK_FUSED_COMMON_FLAGS} ${EXTRA_FLAGS}
                    ${MK_FUSED_COMMON_INCLUDES}
                    -I${OP_HOST_DIR} -I${OP_KERNEL_DIR}
                    ${HOST_SRC} ${LINK_LIBS}
                    -o ${OUT_SO}
            DEPENDS ${FUSED_DEPS}
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            COMMENT "Building fused AscendC operator lib${LIB_NAME}.so"
            VERBATIM
        )
        add_custom_target(fused_op_${LIB_NAME} ALL DEPENDS ${OUT_SO})
        install(FILES ${OUT_SO} DESTINATION ${ASCENDC_FUSED_OPS_DIR})
    endfunction()

    # Minimal host-side AscendC runtime libraries for DeepSeek-V4.1-Flash:
    # - libmoe.so: TP8 UB_MEM IPC window domain (Dsv41DirectReduce)
    # - libmoe_mb.so: eager prefill / fallback sym-288 MoE
    # - libpa_kv_bridge.so: out-of-graph 1-AIV assign_extend_cache_locs_uniform
    # All decode/verify graph steps execute natively in BladeRT via the 27 dsv41_*.o ELFs above.
    mk_add_fused_operator(moe            fused_moe            moe                  USE_MTE USE_HCCL)
    mk_add_fused_operator(moe_mb         fused_moe            moe_mb               USE_MTE)
    mk_add_fused_operator(pa_kv_bridge   pa_kv_bridge         pa_kv_bridge)

    # Host-side torch_npu OpCommand async dispatch bridge (independent of BladeRT headers).
    add_library(dsv41_opcmd SHARED
        "${CMAKE_CURRENT_SOURCE_DIR}/opcmd_bridge/op_host/opcmd_bridge.cpp"
    )
    set_target_properties(dsv41_opcmd PROPERTIES
        INCLUDE_DIRECTORIES "${ASCEND_TOOLKIT_HOME}/include;${TORCH_INCLUDE_DIRS};${TORCH_NPU_DIR}/include"
    )
    target_compile_options(dsv41_opcmd PRIVATE -O3 -fPIC)
    target_link_directories(dsv41_opcmd
        PRIVATE
            ${ASCEND_TOOLKIT_HOME}/lib64
            ${TORCH_LIB_DIR}
            ${TORCH_NPU_LIB_DIR}
    )
    target_link_libraries(dsv41_opcmd
        PRIVATE
            c10
            ${TORCH_NPU_DIR}/lib/libtorch_npu.so
            ascendcl
    )
    set_target_properties(dsv41_opcmd PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/fused_ops"
        OUTPUT_NAME "dsv41_opcmd"
        PREFIX "lib"
        SUFFIX ".so"
        BUILD_WITH_INSTALL_RPATH TRUE
        INSTALL_RPATH "$ORIGIN"
        INSTALL_RPATH_USE_LINK_PATH FALSE
    )
    install(TARGETS dsv41_opcmd
        LIBRARY DESTINATION ${ASCENDC_FUSED_OPS_DIR}
        RUNTIME DESTINATION ${ASCENDC_FUSED_OPS_DIR}
    )
endif()
