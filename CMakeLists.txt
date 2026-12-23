cmake_minimum_required(VERSION 3.20 FATAL_ERROR)
# project(MyProject LANGUAGES CXX)

include(CMakePrintHelpers)

# set(CMAKE_VERBOSE_MAKEFILE ON)

if(UNIX AND NOT APPLE)
    set(LINUX TRUE)
endif()

set(PROJECT_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(PROJECT_BINARY_DIR "${CMAKE_BINARY_DIR}")
set(PROJECT_CACHE_DIR "${PROJECT_ROOT_DIR}/.cache")
if(NOT DEFINED LIBTORCH_DIR)
    if(DEFINED ENV{LIBTORCH_DIR})
        set(LIBTORCH_DIR "$ENV{LIBTORCH_DIR}")
    else()
        set(LIBTORCH_DIR "${PROJECT_ROOT_DIR}/libtorch")
    endif()
endif()
# set(LIBTORCH_STATIC_INSTALL_DIR "${PROJECT_ROOT_DIR}/libtorch_static")
set(BRIDGE_DIR "${PROJECT_ROOT_DIR}/bridge")
set(Torch_DIR "${LIBTORCH_DIR}")

find_package(chpl REQUIRED HINTS ${PROJECT_ROOT_DIR}/cmake/chapel)
list(APPEND CMAKE_MODULE_PATH "${PROJECT_ROOT_DIR}/cmake")
list(APPEND CMAKE_MODULE_PATH "${PROJECT_ROOT_DIR}/cmake/chapel")

project(MyProject LANGUAGES CXX C CHPL)
message(STATUS "Using chpl: ${CMAKE_CHPL_COMPILER}")


if(APPLE)
    set(CMAKE_C_COMPILER "/usr/bin/clang")
    set(CMAKE_CXX_COMPILER "/usr/bin/clang++")
endif()
set(CMAKE_CXX_STANDARD 20)


# download_libtorch overwrites LIBTORCH_DIR when its cache zip is missing, so it
# runs only when LIBTORCH_DIR holds no LibTorch install.
if(NOT EXISTS "${LIBTORCH_DIR}/share/cmake/Torch/TorchConfig.cmake")
    include(LibTorchDL)
    download_libtorch(
        CACHE_DIR ${PROJECT_CACHE_DIR}
        DESTINATION ${LIBTORCH_DIR}
    )
endif()

list(APPEND CMAKE_PREFIX_PATH "${LIBTORCH_DIR}/share/cmake")
# If libtorch_cuda.so is present, the build uses the CUDA libtorch zip.
# TORCH_CUDA_ARCH_LIST selects the nvcc-emitted SASS. "8.0;9.0" runs on A100
# (sm_80) and H200 (sm_90, Hopper). sm_90 is required for the FP8 (_scaled_mm)
# path. Override at configure time to narrow if desired.
if(EXISTS "${LIBTORCH_DIR}/lib/libtorch_cuda.so")
    if(NOT DEFINED TORCH_CUDA_ARCH_LIST)
        set(TORCH_CUDA_ARCH_LIST "8.0;9.0" CACHE STRING "CUDA arch(s) to compile for")
    endif()
    set(CHAI_HAS_CUDA TRUE)
    message(STATUS "ChAI: CUDA libtorch detected; TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}")
else()
    set(CHAI_HAS_CUDA FALSE)
    message(STATUS "ChAI: CPU-only libtorch detected")
endif()
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++23 -lm -ldl ${TORCH_CXX_FLAGS}")


cmake_print_variables(TORCH_LIBRARIES)
cmake_print_variables(TORCH_INCLUDE_DIRS)
cmake_print_variables(TORCH_INSTALL_PREFIX)
cmake_print_variables(TORCH_CXX_FLAGS)
cmake_print_variables(TORCH_LIBRARY)


file(GLOB CHAI_LIB_FILES "${PROJECT_ROOT_DIR}/lib/*.chpl")

# file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/resources_dummy.c "int main(int argc, const char **argv){ return 1; }\n")
# add_executable(ChAI ${CMAKE_CURRENT_BINARY_DIR}/resources_dummy.c)
# # file(GLOB RESOURCE_FILES *.bmp *.wav moose.dat utf8.txt)
# foreach(RESOURCE_FILE ${CHAI_LIB_FILES})
#     add_custom_command(
#         TARGET ChAI 
#         POST_BUILD 
#         COMMAND ${CMAKE_COMMAND} ARGS -E copy_if_different ${RESOURCE_FILE} $<TARGET_FILE_DIR:ChAI>
#     )
# endforeach(RESOURCE_FILE)

# file(COPY ${CHAI_LIB_FILES} DESTINATION ${CMAKE_CURRENT_BINARY_DIR})




add_custom_target(
    ChAI
    ALL
    DEPENDS ${PROJECT_SOURCE_DIR}/lib
    # SOURCES ${CHAI_LIB_FILES}
    # COMMAND ${CMAKE_COMMAND} -E echo "Building ChAI"
)

foreach(RESOURCE_FILE ${CHAI_LIB_FILES})
    add_custom_command(
        TARGET ChAI
        POST_BUILD
        # OUTPUT $<TARGET_FILE_DIR:ChAI>
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${RESOURCE_FILE} ${PROJECT_BINARY_DIR}/lib
        # DEPENDS ${CHAI_LIB_FILES}
    )
endforeach(RESOURCE_FILE)



# foreach(RESOURCE_FILE ${CHAI_LIB_FILES})
#     add_custom_command(
#         TARGET ChAI 
#         POST_BUILD 
#         COMMAND ${CMAKE_COMMAND} ARGS -E copy_if_different ${RESOURCE_FILE} $<TARGET_FILE_DIR:ChAI>
#     )
# endforeach(RESOURCE_FILE)


function(watch)
    set_property(
            DIRECTORY
            APPEND
            PROPERTY CMAKE_CONFIGURE_DEPENDS ${ARGV}
    )
endfunction()



# cmake_print_variables(CHAI_LIB_FILES)

add_library(bridge OBJECT ${BRIDGE_DIR}/include/bridge.h ${BRIDGE_DIR}/lib/bridge.cpp)
set_target_properties(bridge PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_link_libraries(
    bridge
    PRIVATE
    ${TORCH_LIBRARIES}
)

target_include_directories(
    bridge
    PRIVATE
    ${BRIDGE_DIR}/include
    ${LIBTORCH_DIR}/include
    ${LIBTORCH_DIR}/include/torch/csrc/api/include
)

# Distributed data-parallel training (bridge/lib/dist.cpp): ChAI drives
# libtorch's c10d ProcessGroupNCCL and Reducer (the DDP engine). The c10d NCCL
# headers are only active with USE_C10D_NCCL.
if(CHAI_HAS_CUDA)
    target_sources(bridge PRIVATE ${BRIDGE_DIR}/lib/dist.cpp)
    # Chapel-native data parallelism (dist_native.cpp) calls NCCL directly. The
    # symbols come from libtorch_cuda (NCCL statically linked and exported); the
    # header is the vendored copy of the same release.
    target_sources(bridge PRIVATE ${BRIDGE_DIR}/lib/dist_native.cpp)
    set_source_files_properties(${BRIDGE_DIR}/lib/dist_native.cpp PROPERTIES
        INCLUDE_DIRECTORIES "${BRIDGE_DIR}/third_party/nccl-2.21.5")
    set_source_files_properties(${BRIDGE_DIR}/lib/dist.cpp PROPERTIES
        COMPILE_DEFINITIONS "USE_C10D_NCCL;USE_DISTRIBUTED;USE_C10D"
        INCLUDE_DIRECTORIES "${BRIDGE_DIR}/third_party/nccl-2.21.5")
endif()

# Fused conv-net epilogue kernels (bridge/lib/fused_ops.cu), built with nvcc as
# a plain object (no torch headers) and archived into bridge_objs. Its cudart
# references resolve against libtorch's bundled libcudart via
# --copy-dt-needed-entries at the Chapel link step.
set(CHAI_FUSED_OBJ "")
if(CHAI_HAS_CUDA)
    find_program(CHAI_NVCC nvcc HINTS "$ENV{CUDA_HOME}/bin" "$ENV{EBROOTCUDA}/bin")
    if(CHAI_NVCC)
        set(CHAI_FUSED_OBJ "${CMAKE_BINARY_DIR}/chai_fused_ops.o")
        add_custom_command(
            OUTPUT ${CHAI_FUSED_OBJ}
            COMMAND ${CHAI_NVCC} -O3 -std=c++17 -Xcompiler -fPIC
                    -gencode arch=compute_80,code=sm_80
                    -gencode arch=compute_90,code=sm_90
                    -I${BRIDGE_DIR}/include
                    -c ${BRIDGE_DIR}/lib/fused_ops.cu -o ${CHAI_FUSED_OBJ}
            DEPENDS ${BRIDGE_DIR}/lib/fused_ops.cu ${BRIDGE_DIR}/include/chai_fused_ops.h
            COMMENT "nvcc fused_ops.cu")
        target_compile_definitions(bridge PRIVATE CHAI_HAS_FUSED_CUDA=1)
        message(STATUS "ChAI: fused CUDA ops enabled (${CHAI_NVCC})")
    else()
        message(WARNING "ChAI: nvcc not found; fused ops fall back to unfused ATen")
    endif()
endif()

add_library(bridge_objs STATIC $<TARGET_OBJECTS:bridge> ${CHAI_FUSED_OBJ})
set_target_properties(bridge_objs
    PROPERTIES ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

set(BRIDGE_OBJECT_FILES $<TARGET_OBJECTS:bridge>)

# add_custom_command(
#     TARGET bridge
#     POST_BUILD
#     COMMAND ${CMAKE_COMMAND} -E copy_directory
#             "${CMAKE_CURRENT_SOURCE_DIR}/style-transfer/models"
#             "$<TARGET_FILE_DIR:StyleTransfer>/style-transfer/models"
#     COMMENT "NOT! Copying ${PROJECT_ROOT_DIR}/examples/vgg/images to $<TARGET_FILE_DIR:vgg>/images"
# )



file(GLOB LIBTORCH_ALL_LIB_FILES 
    # "${LIBTORCH_DIR}/lib/*.a" 
    "${LIBTORCH_DIR}/lib/*.dylib" 
    "${LIBTORCH_DIR}/lib/*.so")

set(LIBTORCH_ALL_LIBS "")
foreach(lib_path IN LISTS LIBTORCH_ALL_LIB_FILES)
    get_filename_component(lib_name "${lib_path}" NAME_WE)
    list(APPEND LIBTORCH_ALL_LIBS "${lib_name}")
endforeach()


set(REQUIRED_LIBS
    "libtorch"
    "libtorch_cpu"
    "libc10"
)

set(DISALLOWED_LIBS
    "libtorch_python"
)

set(LIBTORCH_LIBS_LINKER_ARGS "")  # Will hold the list of "-l..." flags.
foreach(lib_name IN LISTS LIBTORCH_ALL_LIBS)
    if(lib_name IN_LIST DISALLOWED_LIBS)
        if(lib_name IN_LIST REQUIRED_LIBS)
            message(FATAL_ERROR "Required lib ${lib_name} is disallowed.")
        else()
            message(STATUS "Skipping disallowed lib: ${lib_name}")
            continue()
        endif()
    endif()
    string(REGEX REPLACE "^lib" "" lib_name_short "${lib_name}")
    list(APPEND LIBTORCH_LIBS_LINKER_ARGS "-l${lib_name_short}")
endforeach()

cmake_print_variables(LIBTORCH_LIBS_LINKER_ARGS)
# cmake_print_variables(${BRIDGE_OBJECT_FILES})
# cmake_print_variables(BRIDGE_OBJECT_FILES)


set(LIBTORCH_LIBS_LINKER_ARGS
    "-ltorch"
    # "-ltorch_cpu"
    # "-lc10"
    # "-ltorch_global_deps"
)
cmake_print_variables(LIBTORCH_LIBS_LINKER_ARGS)

# CUDA libs (torch_cuda, c10_cuda) must be linked when libtorch_cuda.so is
# present so runtime CUDA ops resolve; link order matters (torch_cuda before
# c10_cuda). For CPU-only builds these are omitted entirely.
# torch_cuda_linalg is auto-pulled by libtorch_cuda via DT_NEEDED.
set(CHAI_CUDA_LINK_ARGS "")
if(CHAI_HAS_CUDA)
    list(APPEND CHAI_CUDA_LINK_ARGS "-ltorch_cuda" "-lc10_cuda")
endif()

set(CHAI_LINKER_ARGS
    -M ${PROJECT_ROOT_DIR}/lib
    ${BRIDGE_DIR}/include/bridge.h
    -L ${LIBTORCH_DIR}/lib
    ${LIBTORCH_LIBS_LINKER_ARGS}
    ${CHAI_CUDA_LINK_ARGS}
    --ccflags "-I${BRIDGE_DIR}/include -L${PROJECT_ROOT_DIR}/build"
    --ldflags "-L${PROJECT_ROOT_DIR}/build -Wl,-rpath,${LIBTORCH_DIR}/lib"
)


add_executable(TorchBridge ${PROJECT_ROOT_DIR}/lib/Bridge.chpl)
add_dependencies(TorchBridge bridge)
add_dependencies(TorchBridge ChAI)
add_dependencies(TorchBridge bridge_objs)
target_link_options(TorchBridge
    PRIVATE
        -M ${PROJECT_ROOT_DIR}/lib
        ${BRIDGE_DIR}/include/bridge.h
        -L ${LIBTORCH_DIR}/lib
        "-ltorch"
        "-ltorch_cpu"
        "-lc10"
        "-ltorch_global_deps"
        ${CHAI_CUDA_LINK_ARGS}
        ${LIBTORCH_LIBS_LINKER_ARGS}
        --ldflags "-Wl,-rpath,${LIBTORCH_DIR}/lib"
        ${CHAI_LINKER_ARGS}
)

function(chai_add_executable TARGET MAIN_CHPL)
    # (1) Create the executable with the .chpl file + CHAI libs
    add_executable(${TARGET}
        ${MAIN_CHPL}
        ${CHAI_LIB_FILES}
    )

    # (2) Add the standard ChAI/bridge-related dependencies
    add_dependencies(${TARGET}
        ChAI
        bridge_objs
    )

    # (3) Extract just the filename (e.g. "my_test.chpl") for --main-module
    get_filename_component(_main_base ${MAIN_CHPL} NAME)

    # (4) Build a list of all "-M <dir>" flags:
    #     First, always include ${PROJECT_ROOT_DIR}/lib.
    set(_module_dirs "${PROJECT_ROOT_DIR}/lib")
    #     Then, if the caller passed any extra dirs (ARGN), append them.
    if(ARGN)
        list(APPEND _module_dirs ${ARGN})
    endif()

    # Now turn each entry in _module_dirs into a "-M <that-dir>" pair.
    set(_m_flags "")
    foreach(_d       IN LISTS _module_dirs)
        list(APPEND _m_flags "-M" "${_d}")
    endforeach()

    # (5) Finally, attach --main-module, all -M flags, and any CHAI_LINKER_ARGS.
    target_link_options(${TARGET}
        PRIVATE
        --main-module ${_main_base}
        ${_m_flags}
        ${CHAI_LINKER_ARGS}
    )
endfunction()


# add_executable(TinyLayerTest 
#     ${PROJECT_ROOT_DIR}/test/tiny/layer_test.chpl
#     ${CHAI_LIB_FILES}
#     )
# add_dependencies(TinyLayerTest bridge)
# add_dependencies(TinyLayerTest ChAI)
# target_link_options(TinyLayerTest
#     PRIVATE
#         --main-module layer_test.chpl
#         -M ${PROJECT_ROOT_DIR}/lib
#         ${CHAI_LINKER_ARGS}
# )

chai_add_executable(TinyLayerTest 
    ${PROJECT_ROOT_DIR}/test/tiny/layer_test.chpl
    ${PROJECT_ROOT_DIR}/lib
)


# add_executable(TinyBridgeSystemTest 
#     ${PROJECT_ROOT_DIR}/test/tiny/bridge_system_test.chpl
#     ${CHAI_LIB_FILES}
#     )
# add_dependencies(TinyBridgeSystemTest bridge)
# add_dependencies(TinyBridgeSystemTest ChAI)
# add_dependencies(TinyBridgeSystemTest bridge_objs)
# add_dependencies(TinyBridgeSystemTest TorchBridge)
# target_link_options(TinyBridgeSystemTest
#     PRIVATE
#         --main-module bridge_system_test.chpl
#         -M ${PROJECT_ROOT_DIR}/lib
#         ${CHAI_LINKER_ARGS}
# )

chai_add_executable(TinyBridgeSystemTest 
    ${PROJECT_ROOT_DIR}/test/tiny/bridge_system_test.chpl
    ${PROJECT_ROOT_DIR}/lib
)



# chpl test/tiny/layer_test.chpl -M lib bridge/include/bridge.h build/CMakeFiles/bridge.dir/bridge/lib/bridge.cpp.o -L libtorch/lib -ltorch -ltorch_cpu -lc10 -ltorch_global_deps --ldflags "-Wl,-rpath,libtorch/lib"

# chpl --fast -o vgg test.chpl -M ../../lib /Users/iainmoncrief/Documents/Github/ChAI/bridge/include/bridge.h /Users/iainmoncrief/Documents/Github/ChAI/build/CMakeFiles/bridge.dir/bridge/lib/bridge.cpp.o -L /Users/iainmoncrief/Documents/Github/ChAI/libtorch/lib -ltorch -ltorch_cpu -lc10 -ltorch_global_deps --ldflags "-Wl,-rpath,/Users/iainmoncrief/Documents/Github/ChAI/libtorch/lib"

# chpl -o vgg test.chpl $(../../embed_libtorch.sh .)
# chpl --fast -o vgg test.chpl $(../../embed_libtorch.sh .)








add_executable(vgg 
    "${PROJECT_ROOT_DIR}/examples/vgg/test.chpl"
    ${PROJECT_ROOT_DIR}/examples/vgg/VGG.chpl
    ${CHAI_LIB_FILES}
)
add_dependencies(vgg ChAI bridge_objs)
target_link_options(vgg
    PRIVATE
    # -M ${PROJECT_ROOT_DIR}/examples/vgg
    -svggExampleDir="${PROJECT_ROOT_DIR}/examples/vgg"
    ${CHAI_LINKER_ARGS}
)

add_custom_command(
    TARGET vgg
    POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${PROJECT_ROOT_DIR}/examples/vgg/images"
            "$<TARGET_FILE_DIR:vgg>/images"
    COMMENT "Copying ${PROJECT_ROOT_DIR}/examples/vgg/images to $<TARGET_FILE_DIR:vgg>/images"
)

# ./vgg images/frog.jpg

# add_subdirectory(bridge)

add_subdirectory(examples)
add_subdirectory("test")
# add_subdirectory(demos)  # Skipped: the demos need OpenCV



add_executable(MPSTest
    "${PROJECT_ROOT_DIR}/test/tiny/mps.cpp"
)

target_include_directories(MPSTest
    PRIVATE
        ${LIBTORCH_DIR}/include
        ${LIBTORCH_DIR}/include/torch/csrc/api/include
)

target_link_directories(MPSTest
    PRIVATE
        ${LIBTORCH_DIR}/lib
)

target_link_libraries(MPSTest
    PRIVATE 
        -ltorch
        -ltorch_cpu
        -lc10
        -ltorch_global_deps
)