# Browser test pages of the WebGPU backend. They are WebGPU pages like the
# examples, run in headless Chrome by run_browser_tests.py, which reads the
# verdict each page publishes (WebGPUTestPage.hpp). Built with the WebGPU preset
# from examples/CMakeLists.txt: THREEPP_BUILD_TESTS is off under Emscripten and
# these need a browser rather than ctest.

foreach (page webgpu_test_smoke webgpu_test_materials webgpu_test_resize webgpu_test_device_loss
               webgpu_test_cache webgpu_test_sensors webgpu_test_shadows webgpu_test_temporal
               webgpu_test_render_scale webgpu_test_rain webgpu_test_ocean webgpu_test_calibration)
    add_webgpu_page(NAME ${page} TEST)
    target_include_directories(${page} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
endforeach ()

add_webgpu_page(NAME webgpu_test_imgui LINK_IMGUI TEST)
target_include_directories(webgpu_test_imgui PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
