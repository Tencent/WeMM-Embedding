cmake_minimum_required(VERSION 3.16)
project(wemm_embedding_gguf LANGUAGES C CXX)

set(LLAMA_CPP_SOURCE "" CACHE PATH "Path to the pinned llama.cpp checkout")
set(wemm_native_media_dir "")
if(UNIX)
    get_filename_component(wemm_native_media_dir "${CMAKE_CURRENT_SOURCE_DIR}/../native_media" ABSOLUTE)
    get_filename_component(wemm_previous_media_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../native_media" ABSOLUTE)
    # Refresh cached defaults when upgrading an existing build directory.
    if((WEMM_VIDEO_QUANT_AUDIO_DIR STREQUAL "${wemm_previous_media_dir}" OR
        WEMM_VIDEO_QUANT_AUDIO_DIR STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/native_media") AND
       NOT IS_DIRECTORY "${WEMM_VIDEO_QUANT_AUDIO_DIR}")
        set(WEMM_VIDEO_QUANT_AUDIO_DIR "${wemm_native_media_dir}" CACHE PATH "WeMM native media header directory" FORCE)
    endif()
endif()
set(WEMM_VIDEO_QUANT_AUDIO_DIR "${wemm_native_media_dir}" CACHE PATH "WeMM native media header directory")
option(WEMM_BUILD_LLAMA_SERVER "Build the pinned llama.cpp HTTP server" OFF)
find_package(Git REQUIRED)
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp.rev" expected_revision LIMIT_COUNT 1)
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${LLAMA_CPP_SOURCE}" rev-parse HEAD
                RESULT_VARIABLE git_result OUTPUT_VARIABLE llama_revision OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT git_result EQUAL 0 OR NOT llama_revision STREQUAL expected_revision)
    message(FATAL_ERROR "LLAMA_CPP_SOURCE must be at ${expected_revision}")
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER ${WEMM_BUILD_LLAMA_SERVER} CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS ON CACHE BOOL "" FORCE)
add_subdirectory("${LLAMA_CPP_SOURCE}" llama.cpp)

add_executable(wemm-gguf-embed worker.cpp)
target_compile_features(wemm-gguf-embed PRIVATE cxx_std_17)
target_link_libraries(wemm-gguf-embed PRIVATE llama ggml)

add_executable(wemm-native-embed native_worker.cpp)
target_compile_features(wemm-native-embed PRIVATE cxx_std_17)
set_target_properties(wemm-native-embed PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES)
target_include_directories(wemm-native-embed PRIVATE
    "${LLAMA_CPP_SOURCE}/vendor"
    "${LLAMA_CPP_SOURCE}/tools/mtmd")
target_link_libraries(wemm-native-embed PRIVATE mtmd llama ggml ggml-base)
if(WEMM_VIDEO_QUANT_AUDIO_DIR)
    target_compile_definitions(wemm-native-embed PRIVATE WEMM_NATIVE_AUDIO)
    target_include_directories(wemm-native-embed PRIVATE "${WEMM_VIDEO_QUANT_AUDIO_DIR}")
    target_link_libraries(wemm-native-embed PRIVATE ggml-cpu)
endif()
