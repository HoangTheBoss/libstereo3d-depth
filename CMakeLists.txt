cmake_minimum_required(VERSION 3.16)
project(stereo3d_depth LANGUAGES CXX)

option(STEREO3D_DEPTH_BUILD_TESTS "Build libstereo3d-depth unit tests" ON)
option(STEREO3D_DEPTH_ENABLE_NCNN "Enable ncnn Vulkan AI depth backend" ON)

find_package(Threads REQUIRED)

set(STEREO3D_DEPTH_SOURCES
    src/image_ops.cpp
    src/depth_estimator_heuristic.cpp
    src/hud_detector.cpp
    src/stereo_depth.cpp
)

set(STEREO3D_DEPTH_DEFS "")
set(STEREO3D_DEPTH_LIBS Threads::Threads)
set(STEREO3D_DEPTH_INCS "")
set(STEREO3D_DEPTH_SYS_INCS "")

if(STEREO3D_DEPTH_ENABLE_NCNN)
    find_package(ncnn QUIET)
    if(ncnn_FOUND)
        message(STATUS "libstereo3d-depth: enabling ncnn Vulkan backend (find_package)")
        list(APPEND STEREO3D_DEPTH_SOURCES src/depth_estimator_ncnn.cpp)
        list(APPEND STEREO3D_DEPTH_DEFS STEREO3D_HAVE_NCNN=1)
        list(APPEND STEREO3D_DEPTH_LIBS ncnn)
        get_target_property(_ncnn_incs ncnn INTERFACE_INCLUDE_DIRECTORIES)
        if(_ncnn_incs)
            foreach(_inc IN LISTS _ncnn_incs)
                get_filename_component(_inc_name "${_inc}" NAME)
                if(_inc_name STREQUAL "ncnn")
                    get_filename_component(_inc_parent "${_inc}" DIRECTORY)
                    list(APPEND STEREO3D_DEPTH_SYS_INCS "${_inc_parent}")
                endif()
            endforeach()
        endif()
    else()
        find_path(NCNN_INCLUDE_DIR NAMES ncnn/net.h PATHS /usr/include /usr/local/include)
        find_library(NCNN_LIBRARY NAMES ncnn PATHS /usr/lib /usr/local/lib)
        if(NCNN_INCLUDE_DIR AND NCNN_LIBRARY)
            message(STATUS "libstereo3d-depth: enabling ncnn Vulkan backend (${NCNN_LIBRARY})")
            list(APPEND STEREO3D_DEPTH_SOURCES src/depth_estimator_ncnn.cpp)
            list(APPEND STEREO3D_DEPTH_DEFS STEREO3D_HAVE_NCNN=1)
            list(APPEND STEREO3D_DEPTH_INCS "${NCNN_INCLUDE_DIR}")
            list(APPEND STEREO3D_DEPTH_LIBS "${NCNN_LIBRARY}")
            find_library(VULKAN_LIB NAMES vulkan vulkan-1)
            if(VULKAN_LIB)
                list(APPEND STEREO3D_DEPTH_LIBS "${VULKAN_LIB}")
            endif()
        else()
            message(STATUS "libstereo3d-depth: ncnn not found; heuristic CPU depth only")
        endif()
    endif()
endif()

add_library(stereo3d_depth STATIC ${STEREO3D_DEPTH_SOURCES})
add_library(stereo3d::depth ALIAS stereo3d_depth)

target_compile_features(stereo3d_depth PUBLIC cxx_std_17)
set_target_properties(stereo3d_depth PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(stereo3d_depth
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
if(STEREO3D_DEPTH_SYS_INCS)
    target_include_directories(stereo3d_depth SYSTEM PRIVATE ${STEREO3D_DEPTH_SYS_INCS})
endif()
if(STEREO3D_DEPTH_INCS)
    target_include_directories(stereo3d_depth SYSTEM PRIVATE ${STEREO3D_DEPTH_INCS})
endif()
target_compile_definitions(stereo3d_depth PRIVATE ${STEREO3D_DEPTH_DEFS})
if(WIN32)
    target_compile_definitions(stereo3d_depth PRIVATE NOMINMAX)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(stereo3d_depth PRIVATE -Wall -Wextra -Werror)
endif()
target_link_libraries(stereo3d_depth PRIVATE ${STEREO3D_DEPTH_LIBS})

if(STEREO3D_DEPTH_BUILD_TESTS)
    include(CTest)
    if(BUILD_TESTING)
        add_executable(stereo3d_depth_tests tests/test_stereo3d_depth.cpp)
        target_compile_features(stereo3d_depth_tests PRIVATE cxx_std_17)
        if(WIN32)
            target_compile_definitions(stereo3d_depth_tests PRIVATE NOMINMAX)
        endif()
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(stereo3d_depth_tests PRIVATE -Wall -Wextra -Werror)
        endif()
        target_link_libraries(stereo3d_depth_tests PRIVATE stereo3d_depth Threads::Threads)
        add_test(NAME stereo3d_depth_tests COMMAND stereo3d_depth_tests)
    endif()
endif()
