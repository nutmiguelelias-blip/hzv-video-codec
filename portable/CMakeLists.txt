cmake_minimum_required(VERSION 3.16)
project(libhz VERSION 2.0.0 LANGUAGES C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(HZ_BUILD_CLI "Build the standalone hz CLI" ON)
option(HZ_BUILD_SHARED "Build shared libhz library" OFF)
option(HZ_NO_THREADS "Disable optional threading" ON)
option(HZ_ENABLE_HZA "Include HZ Audio sources when present" ON)
option(HZ_ENABLE_HZV "Include HZ Video sources when present" ON)

set(HZ_SOURCES
    src/hz_common.c
)

set(HZ_DEFS)

if(HZ_NO_THREADS)
    list(APPEND HZ_DEFS HZ_NO_THREADS)
endif()

if(HZ_ENABLE_HZA AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/include/hza.h")
    file(GLOB HZA_SRCS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/hza_*.c")
    if(HZA_SRCS)
        list(APPEND HZ_SOURCES ${HZA_SRCS})
        list(APPEND HZ_DEFS HZ_HAVE_HZA HZV_ENABLE_HZA)
    endif()
endif()

if(HZ_ENABLE_HZV AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/include/hzv.h")
    file(GLOB HZV_SRCS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/hzv_*.c")
    if(HZV_SRCS)
        list(APPEND HZ_SOURCES ${HZV_SRCS})
        list(APPEND HZ_DEFS HZ_HAVE_HZV)
    endif()
endif()

if(HZ_BUILD_SHARED)
    add_library(hz SHARED ${HZ_SOURCES})
else()
    add_library(hz STATIC ${HZ_SOURCES})
endif()

target_include_directories(hz PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_definitions(hz PUBLIC ${HZ_DEFS})

if(MSVC)
    target_compile_options(hz PRIVATE /W4 /WX /fp:precise)
else()
    target_compile_options(hz PRIVATE
        -Wall -Wextra -Wpedantic -Werror
        -ffp-contract=off
    )
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "i[3-6]86|x86$")
        target_compile_options(hz PRIVATE -msse2 -mfpmath=sse)
    endif()
    find_library(MATH_LIB m)
    if(MATH_LIB)
        target_link_libraries(hz PUBLIC ${MATH_LIB})
    endif()
endif()

if(HZ_BUILD_CLI)
    add_executable(hz_cli cli/hz_main.c)
    set_target_properties(hz_cli PROPERTIES OUTPUT_NAME hz)
    target_link_libraries(hz_cli PRIVATE hz)
    if(NOT MSVC)
        target_compile_options(hz_cli PRIVATE
            -Wall -Wextra -Wpedantic -Werror
            -ffp-contract=off
        )
    endif()
endif()
