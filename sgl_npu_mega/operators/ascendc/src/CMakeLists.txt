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
file(MAKE_DIRECTORY ${ASCENDC_RUNTIME_DIR} ${ASCENDC_KERNELS_DIR})
set(CCEC ${ASCEND_TOOLKIT_HOME}/tools/bisheng_compiler/bin/ccec)
set(ASCEND_LD ${ASCEND_TOOLKIT_HOME}/tools/bisheng_compiler/bin/ld.lld)

option(BUILD_KERNELS "Recompile AscendC kernels with ccec" ON)
option(BUILD_BLOCKRT "Build the PyTorch ascendc_ops extension" ON)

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
set(_MK_REGISTERED_SRCS "")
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

    # Optional positional args: [SOURCE_DIR [KERNEL_SRC_NAME [EXTRA_COMPILE_FLAG]]]
    set(source_dir "${OP_NAME}")
    if(ARGC GREATER 2)
        set(source_dir "${ARGV2}")
    endif()
    set(kernel_src_name "${OP_NAME}")
    if(ARGC GREATER 3)
        set(kernel_src_name "${ARGV3}")
    endif()
    set(OP_EXTRA_FLAGS "")
    if(ARGC GREATER 4)
        set(OP_EXTRA_FLAGS "${ARGV4}")
    endif()
    list(APPEND _MK_ENABLED_KERNELS "${OP_NAME}")
    set(_MK_ENABLED_KERNELS "${_MK_ENABLED_KERNELS}" PARENT_SCOPE)
    set(OP_BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/${source_dir}")
    set(OP_REGISTER_DIR "${OP_BASE_DIR}/register")
    set(OP_HOST_DIR "${OP_REGISTER_DIR}/op_host")
    set(OP_KERNEL_DIR "${OP_REGISTER_DIR}/op_kernel")

    file(GLOB TILING_SRCS CONFIGURE_DEPENDS "${OP_HOST_DIR}/*tiling*.cpp")
    set(OP_REGISTER_SRC "${OP_REGISTER_DIR}/register_${OP_NAME}.cpp")
    if(NOT EXISTS "${OP_REGISTER_SRC}")
        set(OP_REGISTER_SRC "${OP_REGISTER_DIR}/register_${source_dir}.cpp")
    endif()
    if(EXISTS "${OP_REGISTER_SRC}")
        list(FIND _MK_REGISTERED_SRCS "${OP_REGISTER_SRC}" _REG_IDX)
        if(_REG_IDX EQUAL -1)
            target_sources(mk_operators PRIVATE "${OP_REGISTER_SRC}")
            list(APPEND _MK_REGISTERED_SRCS "${OP_REGISTER_SRC}")
            set(_MK_REGISTERED_SRCS "${_MK_REGISTERED_SRCS}" PARENT_SCOPE)
        endif()
    else()
        message(FATAL_ERROR "Missing operator registration source under ${OP_REGISTER_DIR} for ${OP_NAME}")
    endif()
    if(TILING_SRCS)
        target_sources(mk_operators PRIVATE ${TILING_SRCS})
    endif()

    list(APPEND _ALL_OPERATOR_INCLUDES ${OP_BASE_DIR} ${OP_REGISTER_DIR} ${OP_HOST_DIR} ${OP_KERNEL_DIR})
    set(_ALL_OPERATOR_INCLUDES "${_ALL_OPERATOR_INCLUDES}" PARENT_SCOPE)

    set(KERNEL_SRC "${OP_KERNEL_DIR}/${kernel_src_name}.cpp")
    file(GLOB KERNEL_HEADERS
        "${OP_KERNEL_DIR}/*.hpp" "${OP_KERNEL_DIR}/*.h"
        "${OP_HOST_DIR}/*.hpp" "${OP_HOST_DIR}/*.h")
    file(GLOB COMMON_HEADERS "${CMAKE_CURRENT_SOURCE_DIR}/common/*.h")
    list(APPEND KERNEL_HEADERS ${COMMON_HEADERS})
    set(OP_EXTRA_INCLUDES "")
    set(OP_EXTRA_LD_FLAGS "")
    if(OP_NAME STREQUAL "dual_branch_rms_mx_fp8_kv_scatter")
        list(APPEND KERNEL_HEADERS
            "${CMAKE_CURRENT_SOURCE_DIR}/dsa_masked_scatter/register/op_host/dsa_masked_scatter_tiling.h")
    elseif(OP_NAME STREQUAL "mx_grouped_mlp"
           OR OP_NAME STREQUAL "mx_grouped_mlp_dense" OR OP_NAME STREQUAL "kda_qkvbfg_proj"
           OR OP_NAME STREQUAL "mx_linear_cube"
           OR OP_NAME STREQUAL "mhc_cube_dual_mx")
        if(ARCH_KIND STREQUAL "cube")
            list(APPEND OP_EXTRA_FLAGS -O3 --cce-auto-sync=off -D__AIC__)
        else()
            # mx_grouped_mlp 全标量隔离事件标记，开启 -O3 释放 Blaze BlockMmad 全速流水。
            list(APPEND OP_EXTRA_FLAGS -O3 --cce-auto-sync=off)
        endif()
        set(OP_EXTRA_INCLUDES
            -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/lib
            -I${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/tiling
            -I${MK_BLAZE_ROOT}
            -I${MK_BLAZE_ROOT}/tensor_api/include
            -I${MK_BLAZE_ROOT}/tensor_api
            -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/asc/include
            -I${ASCEND_TOOLKIT_HOME}/${ARCH_PREFIX}/asc)
        set(OP_EXTRA_LD_FLAGS --no-undefined)
        list(APPEND KERNEL_HEADERS "${MK_BLAZE_ROOT}/blaze/gemm/block/block_mmad_qgmm_mx.h")
    endif()

    set(KERNEL_TMP_OBJ "${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}/register/${OP_NAME}.tmp.o")
    set(KERNEL_OBJ "${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}/register/${OP_NAME}.o")

    if(BUILD_KERNELS)
        add_custom_command(
            OUTPUT ${KERNEL_OBJ}
            COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}/register"
            COMMAND ${CCEC} ${MK_CCE_COMMON_FLAGS} ${LIBMEGA_EXTRA_FLAGS}
                    --cce-aicore-arch=${KERNEL_ARCH} ${OP_EXTRA_FLAGS}
                    ${MK_CCE_COMMON_INCLUDES} ${OP_EXTRA_INCLUDES}
                    -o ${KERNEL_TMP_OBJ} ${KERNEL_SRC}
            COMMAND ${ASCEND_LD} -m aicorelinux -Ttext=0 -static ${OP_EXTRA_LD_FLAGS} -o ${KERNEL_OBJ} ${KERNEL_TMP_OBJ}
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

# Capture-only AscendC operators (registered via MK_DEFINE_OP in libmk_operators.a).
mk_add_operator(moe_init_routing vec)
mk_add_operator(moe_init_routing_sparse vec)
mk_add_operator(clipped_swiglu_mx_quant vec mx_quant)
mk_add_operator(mhc_pre_proj vec mhc_pre_sinkhorn)
mk_add_operator(mhc_sinkhorn_rms_norm vec mhc_pre_sinkhorn mhc_sinkhorn -DMK_MHC_MODE=0)
mk_add_operator(mhc_post_sinkhorn vec mhc_pre_sinkhorn mhc_sinkhorn -DMK_MHC_MODE=2)
mk_add_operator(split_kv_prepare vec split_kv_attention)
mk_add_operator(attention_lse_merge vec split_kv_attention)
mk_add_operator(dual_branch_rms_mx_fp8_kv_scatter vec)
mk_add_operator(pack_scatter_dsa_c8_kv vec)
mk_add_operator(dsa_masked_scatter vec)
mk_add_operator(dsa_kpool_write_fused vec)
mk_add_operator(pack_scatter_dsa_fp8_rope0 vec dsa_masked_scatter dsa_masked_scatter -DMK_PACK_ROPE0)
mk_add_operator(kda_fg_conv_recurrent_onorm mix)

# Optional CUBE/MIX operators depend on CANN ops_transformer built-in blaze headers; probe during configure based on build mode and skip if absent without blocking the build.
set(MK_BLAZE_ROOT "${ASCEND_TOOLKIT_HOME}/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/common")
set(MK_BLAZE_MX_GEMM_HEADER "${MK_BLAZE_ROOT}/blaze/gemm/block/block_mmad_qgmm_mx.h")
set(_MK_HAS_BLAZE FALSE)
if(BUILD_KERNELS AND EXISTS "${MK_BLAZE_MX_GEMM_HEADER}")
    set(_MK_HAS_BLAZE TRUE)
endif()
if(_MK_HAS_BLAZE OR (NOT BUILD_KERNELS AND EXISTS "${ASCENDC_KERNELS_DIR}/kda_qkvbfg_proj.o"))
    mk_add_operator(kda_qkvbfg_proj cube)
endif()
if(_MK_HAS_BLAZE OR (NOT BUILD_KERNELS AND EXISTS "${ASCENDC_KERNELS_DIR}/mx_linear_cube.o"))
    mk_add_operator(mx_linear_cube cube)
endif()
if(_MK_HAS_BLAZE OR (NOT BUILD_KERNELS AND EXISTS "${ASCENDC_KERNELS_DIR}/mhc_cube_dual_mx.o"))
    mk_add_operator(mhc_cube_dual_mx mix mhc_cube_fused mhc_cube_fused)
endif()
if(_MK_HAS_BLAZE OR (NOT BUILD_KERNELS AND EXISTS "${ASCENDC_KERNELS_DIR}/mx_grouped_mlp.o"))
    mk_add_operator(mx_grouped_mlp mix)
    if(BUILD_KERNELS OR EXISTS "${ASCENDC_KERNELS_DIR}/mx_grouped_mlp_dense.o")
        mk_add_operator(mx_grouped_mlp_dense mix mx_grouped_mlp mx_grouped_mlp -DMK_MLP_DENSE_PLAN)
    endif()
endif()

string(JOIN "\n" _MK_ENABLED_KERNELS_TEXT ${_MK_ENABLED_KERNELS})
set(_MK_ENABLED_KERNELS_FILE "${CMAKE_CURRENT_BINARY_DIR}/enabled_kernels.txt")
file(WRITE "${_MK_ENABLED_KERNELS_FILE}" "${_MK_ENABLED_KERNELS_TEXT}\n")
install(FILES "${_MK_ENABLED_KERNELS_FILE}" DESTINATION "${ASCENDC_RUNTIME_DIR}")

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
    # Default single-config builds otherwise run the per-replay tensor checks at -O0.
    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES
       AND NOT "${CMAKE_CXX_FLAGS} ${LIBMEGA_EXTRA_FLAGS}" MATCHES "(^|[ ;])-O")
        target_compile_options(ascendc_ops PRIVATE -O3)
    endif()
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
