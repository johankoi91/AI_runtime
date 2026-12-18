cmake_minimum_required(VERSION 3.20)

project(mini_llm_runtime LANGUAGES CXX)

set(_model "${PROJECT_SOURCE_DIR}/build-app/models/hush-real-model.tar.gz")
if(NOT EXISTS "${_model}" AND EXISTS "${PROJECT_SOURCE_DIR}/../VoiceFlowStage.app/Contents/Resources/model.tar.gz")
  set(_model "${PROJECT_SOURCE_DIR}/../VoiceFlowStage.app/Contents/Resources/model.tar.gz")
endif()
set(HUSH_MODEL_BUNDLE_PATH "${_model}" CACHE FILEPATH
    "Hush model bundle to embed in the macOS app")

option(VOICEFLOW_CORE_ONLY "Build the standalone runtime without model adapters and apps" OFF)
find_package(Threads REQUIRED)
include(CTest)

if(APPLE)
  enable_language(OBJCXX)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# The same object files are included in both archives so existing clients
# linking libmini_runtime.a directly remain compatible.
add_library(voiceflow_objects OBJECT
  src/voice_runtime.cpp
  src/voiceflow.cpp
  src/compute_scheduler.cpp
  src/device_scheduler.cpp
  src/audio.cpp
  src/wav.cpp
  src/spectral.cpp
  src/tensor.cpp
  src/memory_pool.cpp
  src/backend/cpu_backend.cpp
  src/kernels/cpu/add.cpp
  src/kernels/cpu/mul.cpp
  src/kernels/cpu/spectrum.cpp
  src/kernels/cpu/istft.cpp
  src/kernels/cpu/activations.cpp
  src/kernels/cpu/gru.cpp
  src/kernels/cpu/conv2d.cpp
  src/kernels/cpu/conv_transpose2d.cpp
  src/kernels/cpu/erb.cpp
  src/kernels/cpu/shape.cpp
  src/kernels/cpu/matmul.cpp
)
target_compile_features(voiceflow_objects PUBLIC cxx_std_20)
target_include_directories(voiceflow_objects PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(voiceflow_objects PUBLIC Threads::Threads)
if(APPLE)
  set_source_files_properties(src/voiceflow.cpp PROPERTIES LANGUAGE OBJCXX)
  target_compile_options(voiceflow_objects PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
  target_link_libraries(voiceflow_objects PUBLIC "-framework Foundation")
endif()
if(NOT MSVC)
  target_compile_options(voiceflow_objects PRIVATE -Wall -Wextra -Wpedantic)
endif()
add_library(voiceflow_core STATIC)
target_link_libraries(voiceflow_core PUBLIC voiceflow_objects)
add_library(VoiceFlow::Core ALIAS voiceflow_core)

add_executable(voiceflow_example examples/voiceflow_core.cpp)
target_link_libraries(voiceflow_example PRIVATE VoiceFlow::Core)
set_target_properties(voiceflow_example PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)

if(BUILD_TESTING)
  add_executable(voice_runtime_tests tests/voice_runtime_tests.cpp)
  target_link_libraries(voice_runtime_tests PRIVATE VoiceFlow::Core)
  set_target_properties(voice_runtime_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
  add_test(NAME voice_runtime_tests COMMAND voice_runtime_tests)
  add_executable(compute_scheduler_tests tests/compute_scheduler_tests.cpp)
  target_link_libraries(compute_scheduler_tests PRIVATE VoiceFlow::Core)
  set_target_properties(compute_scheduler_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
  add_test(NAME compute_scheduler_tests COMMAND compute_scheduler_tests)
  add_test(NAME voiceflow_example COMMAND voiceflow_example)
  add_executable(device_scheduler_tests tests/device_scheduler_tests.cpp)
  target_link_libraries(device_scheduler_tests PRIVATE VoiceFlow::Core)
  add_test(NAME device_scheduler_tests COMMAND device_scheduler_tests)
endif()

install(TARGETS voiceflow_core ARCHIVE DESTINATION lib COMPONENT VoiceFlowCore)
install(FILES
  include/runtime/voice_admission.h include/runtime/voice_runtime.h include/runtime/voiceflow_stream.h
  include/runtime/device_scheduler.h include/runtime/compute_scheduler.h include/runtime/cpu_backend.h
  include/runtime/backend.h include/runtime/audio.h include/runtime/memory_pool.h
  include/runtime/storage.h include/runtime/tensor.h include/runtime/dtype.h
  include/runtime/trace.h DESTINATION include/runtime COMPONENT VoiceFlowCore)
install(FILES examples/voiceflow_core.cpp DESTINATION examples COMPONENT VoiceFlowCore)

if(VOICEFLOW_CORE_ONLY)
  return()
endif()

find_package(ZLIB REQUIRED)
add_library(mini_runtime
  src/voiceflow_hush.cpp
  src/weights.cpp
  src/onnx_weights.cpp
  src/onnx_plan.cpp
  src/graph_partition.cpp
  src/hush_bundle.cpp
  src/hush_model.cpp
  src/hush_session.cpp
  src/hush_frontend.cpp
  src/onnx_executor.cpp
  src/graph.cpp
  src/executor.cpp
)
target_link_libraries(mini_runtime PRIVATE voiceflow_objects)
add_library(voiceflow_rtc_adapter STATIC EXCLUDE_FROM_ALL src/voiceflow_rtc.cpp)
target_link_libraries(voiceflow_rtc_adapter PUBLIC mini_runtime)

if(APPLE)
  foreach(tool voiceflow_realtime voiceflow_listen voiceflow_routes voiceflow_diagnostics voiceflow_holdout voiceflow_pressure voiceflow_energy voiceflow_ane_batch)
    add_executable(${tool} apps/${tool}.mm)
    target_link_libraries(${tool} PRIVATE mini_runtime "-framework Foundation")
    target_compile_options(${tool} PRIVATE -fobjc-arc -Wall -Wextra)
    set_target_properties(${tool} PROPERTIES OBJCXX_STANDARD 20 RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
  endforeach()
  add_executable(hush_stream examples/hush_stream.cpp)
  target_link_libraries(hush_stream PRIVATE mini_runtime)
  set_target_properties(hush_stream PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
  add_executable(monitor_export EXCLUDE_FROM_ALL apps/monitor_export.cpp)
  target_link_libraries(monitor_export PRIVATE mini_runtime)
  set_target_properties(monitor_export PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
  target_sources(mini_runtime PRIVATE
    src/hush_gru_accelerate.cpp
    src/hush_plan.cpp
    src/projection_router.cpp
    src/hush_device_projection.mm
    src/hush_df_metal.mm
    src/hush_runtime.cpp
    src/hush_topology.cpp
    src/kernels/cpu/hush_ops.cpp
    src/backend/metal_backend.mm
    src/telemetry/influxdb_sink.mm
  )
endif()

target_include_directories(mini_runtime PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_compile_features(mini_runtime PUBLIC cxx_std_20)
target_link_libraries(mini_runtime PRIVATE ZLIB::ZLIB Threads::Threads)

if(APPLE)
  target_link_libraries(mini_runtime PRIVATE "-framework Accelerate" "-framework Metal" "-framework Foundation" "-framework CoreML")
  target_compile_options(mini_runtime PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
endif()

if(MSVC)
  target_compile_options(mini_runtime PRIVATE /W4)
else()
  target_compile_options(mini_runtime PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(APPLE)
  # Build the self-contained desktop app when the model is available.
  if(EXISTS "${HUSH_MODEL_BUNDLE_PATH}")
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(stage_page "${PROJECT_BINARY_DIR}/showcase/index.html")
    add_custom_command(OUTPUT "${stage_page}"
      COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/apps/voiceflow_showcase.py"
              --output "${stage_page}"
      DEPENDS apps/voiceflow_showcase.py apps/voiceflow_showcase.html
              docs/heterogeneous/evidence/gaps/regular.json.gz
              docs/heterogeneous/routes.html docs/heterogeneous/diagnostics.html
              docs/heterogeneous/final.html
      VERBATIM)
    set(stage_resources
      "${PROJECT_SOURCE_DIR}/apps/resources/HUSH-LICENSE.txt"
      "${PROJECT_SOURCE_DIR}/apps/resources/THIRD_PARTY_NOTICES.md"
      "${PROJECT_SOURCE_DIR}/apps/resources/VoiceFlowStage.icns"
      "${PROJECT_SOURCE_DIR}/apps/resources/hush-demo-target.wav"
      "${PROJECT_SOURCE_DIR}/apps/resources/hush-demo-background.wav")
    add_executable(VoiceFlowStage MACOSX_BUNDLE
      apps/voiceflow_stage.mm apps/voiceflow_live.mm apps/voiceflow_mic_session.mm
      apps/voiceflow_monitor.mm apps/voiceflow_monitor_unit.mm
      apps/voiceflow_capture.mm "${stage_page}" ${stage_resources})
    add_dependencies(VoiceFlowStage monitor_export)
    set_source_files_properties("${stage_page}" ${stage_resources} PROPERTIES MACOSX_PACKAGE_LOCATION Resources)
    target_compile_options(VoiceFlowStage PRIVATE -fobjc-arc -Wall -Wextra)
    target_link_libraries(VoiceFlowStage PRIVATE mini_runtime "-framework Cocoa" "-framework WebKit"
      "-framework AVFoundation" "-framework AudioToolbox" "-framework CoreAudio" "-framework AudioUnit")
    set_target_properties(VoiceFlowStage PROPERTIES
      OBJCXX_STANDARD 20 RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin
      MACOSX_BUNDLE_INFO_PLIST "${PROJECT_SOURCE_DIR}/apps/VoiceFlowStage-Info.plist.in"
      MACOSX_BUNDLE_ICON_FILE "VoiceFlowStage.icns"
      MACOSX_BUNDLE_GUI_IDENTIFIER org.voiceflow.hackday.stage
      MACOSX_BUNDLE_BUNDLE_NAME "声流 Runtime"
      MACOSX_BUNDLE_SHORT_VERSION_STRING "1.5" MACOSX_BUNDLE_BUNDLE_VERSION "7")
    set_property(TARGET VoiceFlowStage APPEND PROPERTY LINK_DEPENDS
      "${stage_page}" "${HUSH_MODEL_BUNDLE_PATH}" ${stage_resources})
    add_custom_command(TARGET VoiceFlowStage POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${HUSH_MODEL_BUNDLE_PATH}"
        "$<TARGET_BUNDLE_DIR:VoiceFlowStage>/Contents/Resources/model.tar.gz"
      COMMAND /usr/bin/codesign --force --sign - "$<TARGET_BUNDLE_DIR:VoiceFlowStage>" VERBATIM)
  endif()

endif()

if(BUILD_TESTING)
  add_executable(voiceflow_rtc_tests tests/voiceflow_rtc_tests.cpp)
  target_link_libraries(voiceflow_rtc_tests PRIVATE voiceflow_rtc_adapter)
  set_target_properties(voiceflow_rtc_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
  add_test(NAME voiceflow_rtc_tests COMMAND voiceflow_rtc_tests)

  add_executable(mini_runtime_tests tests/runtime_tests.cpp)
  target_link_libraries(mini_runtime_tests PRIVATE mini_runtime)
  set_target_properties(mini_runtime_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
  add_test(NAME mini_runtime_tests COMMAND mini_runtime_tests)

  if(APPLE)
    add_executable(scheduler_cost EXCLUDE_FROM_ALL benchmarks/hush_system/scheduler_cost.cpp)
    target_link_libraries(scheduler_cost PRIVATE VoiceFlow::Core)
    set_target_properties(scheduler_cost PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
    add_executable(hush_transitions EXCLUDE_FROM_ALL benchmarks/hush_system/hush_transitions.cpp)
    target_link_libraries(hush_transitions PRIVATE mini_runtime)
    set_target_properties(hush_transitions PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
    add_executable(voiceflow_capture_tests tests/voiceflow_capture_tests.mm)
    target_link_libraries(voiceflow_capture_tests PRIVATE "-framework Foundation" "-framework AudioToolbox")
    target_compile_options(voiceflow_capture_tests PRIVATE -fobjc-arc -Wall -Wextra -Wpedantic)
    set_target_properties(voiceflow_capture_tests PROPERTIES OBJCXX_STANDARD 20 RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
    add_test(NAME voiceflow_capture_tests COMMAND voiceflow_capture_tests)
    add_executable(hush_recovery benchmarks/hush_system/recovery.cpp)
    add_executable(hush_residency benchmarks/hush_system/residency.cpp)
    add_executable(hush_residency_tests tests/hush_residency.cpp)
    foreach(target IN ITEMS hush_residency hush_residency_tests hush_recovery)
      target_include_directories(${target} PRIVATE src)
      target_link_libraries(${target} PRIVATE mini_runtime)
      set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
    endforeach()
    foreach(check IN ITEMS hush_overload_tests hush_ops_tests hush_cooperation_runtime hush_cooperation_tests hush_runtime_tests hush_df_metal_tests hush_topology_tests graph_partition_tests hush_plan_tests voiceflow_gru_tests
                           voiceflow_slice_equivalence voiceflow_tests)
      add_executable(${check} tests/${check}.cpp)
      target_link_libraries(${check} PRIVATE mini_runtime)
      set_target_properties(${check} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
    endforeach()
    add_test(NAME hush_ops_tests COMMAND hush_ops_tests)
    if(EXISTS "${HUSH_MODEL_BUNDLE_PATH}")
      add_test(NAME hush_stream COMMAND hush_stream "${HUSH_MODEL_BUNDLE_PATH}")
      add_test(NAME hush_df_metal_tests COMMAND hush_df_metal_tests "${HUSH_MODEL_BUNDLE_PATH}")
      add_test(NAME graph_partition_tests COMMAND graph_partition_tests "${HUSH_MODEL_BUNDLE_PATH}")
      add_test(NAME hush_topology_tests COMMAND hush_topology_tests "${HUSH_MODEL_BUNDLE_PATH}")
      foreach(check IN ITEMS hush_overload_tests hush_residency_tests hush_cooperation_runtime hush_cooperation_tests hush_runtime_tests hush_plan_tests voiceflow_gru_tests voiceflow_slice_equivalence voiceflow_tests)
        add_test(NAME ${check} COMMAND ${check} "${HUSH_MODEL_BUNDLE_PATH}"
          "${PROJECT_SOURCE_DIR}/apps/resources/hush-demo-target.wav"
          "${PROJECT_SOURCE_DIR}/apps/resources/hush-demo-background.wav")
      endforeach()
    endif()
    if(TEST hush_cooperation_tests)
      set_tests_properties(hush_overload_tests hush_residency_tests hush_cooperation_tests hush_cooperation_runtime PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    add_executable(hush_memory_tests tests/hush_memory_tests.mm)
    target_link_libraries(hush_memory_tests PRIVATE mini_runtime "-framework Foundation")
    target_compile_options(hush_memory_tests PRIVATE -fobjc-arc)
    set_target_properties(hush_memory_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
    add_test(NAME hush_memory_tests COMMAND hush_memory_tests)
    set_tests_properties(hush_memory_tests PROPERTIES SKIP_RETURN_CODE 77)
    if(EXISTS "${HUSH_MODEL_BUNDLE_PATH}")
      set_tests_properties(hush_memory_tests PROPERTIES ENVIRONMENT "HUSH_MODEL_BUNDLE=${HUSH_MODEL_BUNDLE_PATH}")
    endif()
  endif()
endif()
