# add_webgpu_page(NAME <name> [SOURCES <files>...] [PRELOAD <dir>@<mount>...]
#                 [ASSET_LOADER <file>] [LINK_IMGUI] [TEST])
#
# A browser page for the WebGPU backend: <name>.html (+ .js, .wasm) in the
# runtime output directory, built on examples/webgpu/webgpu_shell.html. The
# Emdawnwebgpu, pthread and ASYNCIFY link options come from threepp's INTERFACE
# link options; this adds the GLFW window and input layer (no WebGL context is
# created: the canvas gets a WebGPU context instead) and the shell. TEST pages
# are left out of the example index.

function(add_webgpu_page)

    set(flags LINK_IMGUI TEST)
    set(oneValueArgs NAME ASSET_LOADER)
    set(multiValueArgs SOURCES PRELOAD)
    cmake_parse_arguments(arg "${flags}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT arg_SOURCES)
        set(arg_SOURCES "${arg_NAME}.cpp")
    endif ()

    add_executable("${arg_NAME}" ${arg_SOURCES})
    target_link_libraries("${arg_NAME}" PRIVATE threepp)
    target_compile_definitions("${arg_NAME}" PRIVATE DATA_FOLDER="data")
    if (arg_LINK_IMGUI)
        target_link_libraries("${arg_NAME}" PRIVATE imgui::imgui)
    endif ()

    set(webgpuRuntimeMethods requestFullscreen HEAPU8 HEAPF32)
    if (arg_ASSET_LOADER)
        list(APPEND webgpuRuntimeMethods FS_createPath FS_createDataFile addRunDependency removeRunDependency)
        target_link_options("${arg_NAME}" PRIVATE
                "SHELL:--pre-js \"${arg_ASSET_LOADER}\""
                "SHELL:-sFORCE_FILESYSTEM=1")
        set_property(TARGET "${arg_NAME}" APPEND PROPERTY LINK_DEPENDS "${arg_ASSET_LOADER}")
    endif ()
    list(JOIN webgpuRuntimeMethods "," webgpuRuntimeMethods)
    target_link_options("${arg_NAME}" PRIVATE
            "SHELL:-sUSE_GLFW=3"
            "SHELL:-sNO_DISABLE_EXCEPTION_CATCHING"
            "SHELL:-sEXPORTED_RUNTIME_METHODS=[${webgpuRuntimeMethods}]"
            "SHELL:--shell-file \"${PROJECT_SOURCE_DIR}/examples/webgpu/webgpu_shell.html\""
            "$<$<CONFIG:Debug>:-sASSERTIONS>")
    foreach (preload ${arg_PRELOAD})
        target_link_options("${arg_NAME}" PRIVATE "SHELL:--preload-file \"${preload}\"")
    endforeach ()
    # Relink when the shell changes: it is an input of the .html.
    set_property(TARGET "${arg_NAME}" APPEND PROPERTY LINK_DEPENDS
            "${PROJECT_SOURCE_DIR}/examples/webgpu/webgpu_shell.html")
    set_target_properties("${arg_NAME}" PROPERTIES SUFFIX ".html")

    if (NOT arg_TEST)
        set_property(GLOBAL APPEND PROPERTY THREEPP_WEB_EXAMPLES "${arg_NAME}")
    endif ()

endfunction()
