add_webgpu_page(NAME "webgpu_smoke")

find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(USV_ASSET_DIR "${CMAKE_BINARY_DIR}/usv-assets")
get_filename_component(USV_EMSCRIPTEN_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
set(USV_ASSET_LOADER "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/usv_radar_sonar_web.assets.js")
set(USV_ASSET_DATA "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/usv_radar_sonar_web.data")

# Validate before every requested USV build, including when an input has been
# deleted. The script retains existing output timestamps if the hashes match.
add_custom_target(usv_web_assets
        COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/scripts/package_usv_web_assets.py"
                --repo "${PROJECT_SOURCE_DIR}"
                --manifest "examples/webgpu/usv_assets.json"
                --out "${USV_ASSET_DIR}"
                --packager "${USV_EMSCRIPTEN_DIR}/tools/file_packager.py"
                --package-dir "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
        BYPRODUCTS "${USV_ASSET_LOADER}" "${USV_ASSET_DATA}" "${USV_ASSET_DATA}.gz"
        COMMENT "Validating and packaging the USV WebGPU assets"
        VERBATIM)

add_webgpu_page(NAME "usv_radar_sonar_web" LINK_IMGUI ASSET_LOADER "${USV_ASSET_LOADER}")
add_dependencies(usv_radar_sonar_web usv_web_assets)
target_include_directories(usv_radar_sonar_web PRIVATE
        "${PROJECT_SOURCE_DIR}/src/external/nlohmann"
        "${PROJECT_SOURCE_DIR}/src/external/stb")
