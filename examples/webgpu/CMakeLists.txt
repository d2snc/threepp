add_example(NAME "webgpu_smoke" WEB)

find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(USV_ASSET_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/usv_assets.json")
set(USV_ASSET_DIR "${CMAKE_BINARY_DIR}/usv-assets")
set(USV_ASSET_STAMP "${USV_ASSET_DIR}/.asset-stamp")
file(READ "${USV_ASSET_MANIFEST}" USV_ASSET_JSON)
string(JSON USV_ASSET_COUNT LENGTH "${USV_ASSET_JSON}" files)
math(EXPR USV_ASSET_LAST "${USV_ASSET_COUNT} - 1")
set(USV_ASSET_INPUTS)
foreach (INDEX RANGE 0 ${USV_ASSET_LAST})
    string(JSON RELATIVE_PATH MEMBER "${USV_ASSET_JSON}" files ${INDEX})
    list(APPEND USV_ASSET_INPUTS "${PROJECT_SOURCE_DIR}/${RELATIVE_PATH}")
endforeach ()

add_custom_command(
        OUTPUT "${USV_ASSET_STAMP}"
        COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/scripts/package_usv_web_assets.py"
                --repo "${PROJECT_SOURCE_DIR}"
                --manifest "examples/webgpu/usv_assets.json"
                --out "${USV_ASSET_DIR}"
        DEPENDS
                "${PROJECT_SOURCE_DIR}/scripts/package_usv_web_assets.py"
                "${USV_ASSET_MANIFEST}"
                ${USV_ASSET_INPUTS}
        BYPRODUCTS "${USV_ASSET_DIR}/sha256.json"
        COMMENT "Validating and staging the USV WebGPU assets"
        VERBATIM)
add_custom_target(usv_web_assets DEPENDS "${USV_ASSET_STAMP}")

add_example(NAME "usv_radar_sonar_web" WEB)
add_dependencies(usv_radar_sonar_web usv_web_assets)
target_link_options(usv_radar_sonar_web PRIVATE
        "SHELL:--preload-file ${USV_ASSET_DIR}@/assets")
