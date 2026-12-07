# cmake-modules/HipifyHelpers.cmake
# Adapted from github.com/s769/FFTMatvec for on-the-fly CUDA->HIP translation.

function(hipify_directory)
    set(options)
    set(oneValueArgs BASE_CUDA_DIR OUTPUT_HIP_DIR GENERATED_HIP_SOURCES_VAR GENERATED_HIP_HEADERS_VAR)
    set(multiValueArgs INPUT_FILES_LIST)
    cmake_parse_arguments(ARG "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if(NOT ARG_BASE_CUDA_DIR OR NOT ARG_OUTPUT_HIP_DIR OR NOT ARG_INPUT_FILES_LIST)
        message(FATAL_ERROR "hipify_directory: Missing required arguments.")
    endif()

    find_program(HIPIFY_PERL_EXECUTABLE hipify-perl
        HINTS ENV ROCM_PATH /opt/rocm/bin /opt/rocm-7.2.0/bin /opt/rocm-6.4.2/bin
        DOC "Path to hipify-perl executable")

    if(NOT HIPIFY_PERL_EXECUTABLE)
        message(FATAL_ERROR "hipify-perl not found. Load a rocm module or set ROCM_PATH.")
    endif()

    set(CURRENT_GENERATED_SOURCES "")
    set(CURRENT_GENERATED_HEADERS "")

    foreach(INPUT_FILE_FULL_PATH ${ARG_INPUT_FILES_LIST})
        file(RELATIVE_PATH RELATIVE_INPUT_FILE "${ARG_BASE_CUDA_DIR}" "${INPUT_FILE_FULL_PATH}")

        get_filename_component(INPUT_FILE_NAME_WE "${RELATIVE_INPUT_FILE}" NAME_WE)
        get_filename_component(INPUT_FILE_EXT "${RELATIVE_INPUT_FILE}" EXT)
        get_filename_component(INPUT_FILE_DIR_RELATIVE "${RELATIVE_INPUT_FILE}" DIRECTORY)

        # Preserve compound extensions like .inc.cuh (NAME_WE splits at first dot)
        get_filename_component(INPUT_FILE_NAME "${RELATIVE_INPUT_FILE}" NAME)
        string(REGEX REPLACE "\\.[^.]+$" "" INPUT_BASE_NO_LAST_EXT "${INPUT_FILE_NAME}")
        string(REGEX MATCH "\\.[^.]+$" INPUT_LAST_EXT "${INPUT_FILE_NAME}")

        set(HIP_OUTPUT_SUBDIR "${ARG_OUTPUT_HIP_DIR}/${INPUT_FILE_DIR_RELATIVE}")
        file(MAKE_DIRECTORY "${HIP_OUTPUT_SUBDIR}")

        if("${INPUT_LAST_EXT}" STREQUAL ".cu")
            set(HIP_OUTPUT_FILE "${HIP_OUTPUT_SUBDIR}/${INPUT_BASE_NO_LAST_EXT}.hip.cpp")
            set_source_files_properties("${HIP_OUTPUT_FILE}" PROPERTIES LANGUAGE HIP)
        else()
            set(HIP_OUTPUT_FILE "${HIP_OUTPUT_SUBDIR}/${INPUT_FILE_NAME}")
        endif()

        add_custom_command(
            OUTPUT "${HIP_OUTPUT_FILE}"
            COMMAND "${HIPIFY_PERL_EXECUTABLE}" "${INPUT_FILE_FULL_PATH}" -o "${HIP_OUTPUT_FILE}"
            COMMAND sed -i -E "/^[[:space:]]*#[[:space:]]*include[[:space:]]*(\"\"|<>)/d" "${HIP_OUTPUT_FILE}"
            COMMAND perl -0777 -i -pe "s/reinterpret_cast<const void\\*>\\(([^()<>]+<[^()<>]+)\\)(,\\s*[^()<>]+>)/reinterpret_cast<const void*>(\$1\$2)/g" "${HIP_OUTPUT_FILE}"
            DEPENDS "${INPUT_FILE_FULL_PATH}"
            COMMENT "Hipifying ${RELATIVE_INPUT_FILE}"
            VERBATIM
        )

        if("${INPUT_LAST_EXT}" STREQUAL ".cu" OR "${INPUT_LAST_EXT}" STREQUAL ".cpp" OR "${INPUT_LAST_EXT}" STREQUAL ".cc" OR "${INPUT_LAST_EXT}" STREQUAL ".cxx")
            list(APPEND CURRENT_GENERATED_SOURCES "${HIP_OUTPUT_FILE}")
        else()
            list(APPEND CURRENT_GENERATED_HEADERS "${HIP_OUTPUT_FILE}")
        endif()
    endforeach()

    if(ARG_GENERATED_HIP_SOURCES_VAR)
        set(${ARG_GENERATED_HIP_SOURCES_VAR} ${CURRENT_GENERATED_SOURCES} PARENT_SCOPE)
    endif()
    if(ARG_GENERATED_HIP_HEADERS_VAR)
        set(${ARG_GENERATED_HIP_HEADERS_VAR} ${CURRENT_GENERATED_HEADERS} PARENT_SCOPE)
    endif()
endfunction()
