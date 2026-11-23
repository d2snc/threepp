# Embed one WGSL file into a C++ header as a raw string literal.
#
# Script mode, invoked per shader by a build-time custom command:
#
#   cmake -DIN=<file.wgsl> -DOUT=<file.wgsl.hpp> -DNAME=<identifier> -P EmbedWgsl.cmake
#
# As with EmbedGlsl.cmake, the point of a custom command is that the header
# depends on the .wgsl in the build graph: editing a shader re-embeds it on the
# next `cmake --build`. The delimiter is WGSL rather than the empty one because
# WGSL attribute syntax such as @location(0) puts ")" right before a quote
# often enough that a bare R"( ... )" would one day end early.

if (NOT IN OR NOT OUT OR NOT NAME)
    message(FATAL_ERROR "EmbedWgsl.cmake: IN, OUT and NAME are all required")
endif ()

file(READ "${IN}" text)
string(FIND "${text}" ")WGSL\"" clash)
if (NOT clash EQUAL -1)
    message(FATAL_ERROR "EmbedWgsl.cmake: ${IN} contains the raw-string terminator )WGSL\"")
endif ()
get_filename_component(fileName "${IN}" NAME)

file(WRITE "${OUT}"
        "// Generated from ${fileName} by cmake/EmbedWgsl.cmake. Do not edit.\n"
        "#ifndef THREEPP_WGSL_${NAME}_HPP\n"
        "#define THREEPP_WGSL_${NAME}_HPP\n\n"
        "namespace threepp::webgpu::wgsl {\n\n"
        "    inline constexpr const char* ${NAME}File = \"${fileName}\";\n"
        "    inline constexpr const char* ${NAME} = R\"WGSL(${text})WGSL\";\n\n"
        "}\n\n"
        "#endif\n")
