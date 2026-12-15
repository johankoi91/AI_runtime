cmake_minimum_required(VERSION 3.20)

project(mini_llm_runtime LANGUAGES CXX)

set(HUSH_MODEL_BUNDLE_PATH "/tmp/hush-real-model.tar.gz" CACHE FILEPATH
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
endif()

install(TARGETS voiceflow_core ARCHIVE DESTINATION lib COMPONENT VoiceFlowCore)
install(FILES
  include/runtime/voice_runtime.h include/runtime/voiceflow_stream.h
  include/runtime/compute_scheduler.h include/runtime/cpu_backend.h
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
  target_sources(mini_runtime PRIVATE
    src/backend/metal_backend.mm
    src/telemetry/influxdb_sink.mm
  )
endif()

target_include_directories(mini_runtime PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_compile_features(mini_runtime PUBLIC cxx_std_20)
target_link_libraries(mini_runtime PRIVATE ZLIB::ZLIB Threads::Threads)

if(APPLE)
  target_link_libraries(mini_runtime PRIVATE "-framework Metal" "-framework Foundation")
  target_compile_options(mini_runtime PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
endif()

if(MSVC)
  target_compile_options(mini_runtime PRIVATE /W4)
else()
  target_compile_options(mini_runtime PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(mini_runtime_demo apps/demo.cpp)
target_link_libraries(mini_runtime_demo PRIVATE mini_runtime)
set_target_properties(mini_runtime_demo PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin
)

add_executable(hush_real_probe apps/hush_real_probe.cpp)
target_link_libraries(hush_real_probe PRIVATE mini_runtime)
set_target_properties(hush_real_probe PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin
)

add_executable(hush_benchmark apps/hush_benchmark.cpp)
target_link_libraries(hush_benchmark PRIVATE mini_runtime)
set_target_properties(hush_benchmark PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin
)

add_executable(meeting_foreground apps/meeting_foreground.cpp)
target_link_libraries(meeting_foreground PRIVATE mini_runtime)
set_target_properties(meeting_foreground PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)

add_executable(hush_stability apps/hush_stability.cpp)
target_link_libraries(hush_stability PRIVATE mini_runtime)
set_target_properties(hush_stability PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin
)

add_executable(hush_wav_demo apps/hush_wav_demo.cpp)
target_link_libraries(hush_wav_demo PRIVATE mini_runtime)
set_target_properties(hush_wav_demo PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)

add_executable(hush_quality apps/hush_quality.cpp)
target_link_libraries(hush_quality PRIVATE mini_runtime)
set_target_properties(hush_quality PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)

if(APPLE)
  add_executable(hush_interference_demo apps/hush_interference_demo.mm)
  target_compile_definitions(hush_interference_demo PRIVATE HUSH_DEMO_AUDIO_DIR="${PROJECT_SOURCE_DIR}/apps/resources")
  target_link_libraries(hush_interference_demo PRIVATE mini_runtime "-framework AVFoundation")
  target_compile_options(hush_interference_demo PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
  set_target_properties(hush_interference_demo PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
endif()

add_executable(hush_inspect apps/hush_inspect.cpp)
target_link_libraries(hush_inspect PRIVATE mini_runtime)
set_target_properties(hush_inspect PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin
)

if(APPLE)
  set(VOICEFLOW_AGORA_HEADERS "" CACHE PATH "Optional Agora RTC C++ SDK Headers directory")
  add_executable(voiceflow_rtc apps/voiceflow_rtc.cpp)
  target_link_libraries(voiceflow_rtc PRIVATE voiceflow_rtc_adapter)
  set_target_properties(voiceflow_rtc PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
  if(VOICEFLOW_AGORA_HEADERS)
    target_include_directories(voiceflow_rtc SYSTEM PRIVATE "${VOICEFLOW_AGORA_HEADERS}")
    target_compile_definitions(voiceflow_rtc PRIVATE VOICEFLOW_AGORA_OBSERVER=1)
  endif()
  add_executable(VoiceFlow MACOSX_BUNDLE apps/voiceflow_player.mm)
  target_link_libraries(VoiceFlow PRIVATE "-framework Cocoa" "-framework WebKit")
  target_compile_options(VoiceFlow PRIVATE -fobjc-arc)
  set_target_properties(VoiceFlow PROPERTIES
    OBJCXX_STANDARD 20 RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin
    MACOSX_BUNDLE_GUI_IDENTIFIER com.airuntime.VoiceFlow
    MACOSX_BUNDLE_BUNDLE_NAME "声流 Runtime")
  set(vf_report "${CMAKE_CURRENT_SOURCE_DIR}/docs/1215/voiceflow/replay.html")
  if(EXISTS "${vf_report}")
    set_source_files_properties("${vf_report}" PROPERTIES MACOSX_PACKAGE_LOCATION Resources)
    set_property(TARGET VoiceFlow APPEND PROPERTY LINK_DEPENDS "${vf_report}")
    target_sources(VoiceFlow PRIVATE "${vf_report}")
    add_custom_command(TARGET VoiceFlow POST_BUILD
      COMMAND /usr/bin/codesign --force --sign - "$<TARGET_BUNDLE_DIR:VoiceFlow>")
  endif()

  add_executable(voiceflow_demo apps/voiceflow_demo.mm)
  target_link_libraries(voiceflow_demo PRIVATE mini_runtime "-framework Foundation")
  target_compile_options(voiceflow_demo PRIVATE -fobjc-arc -Wall -Wextra -Wpedantic)
  set_target_properties(voiceflow_demo PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)

  add_executable(voiceflow_metal apps/voiceflow_metal.mm)
  target_link_libraries(voiceflow_metal PRIVATE "-framework Foundation" "-framework Metal" "-framework Accelerate")
  target_compile_options(voiceflow_metal PRIVATE -fobjc-arc -Wall -Wextra -Wpedantic)
  set_target_properties(voiceflow_metal PROPERTIES OBJCXX_STANDARD 20 RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)

  add_executable(voiceflow_coreml apps/voiceflow_coreml.mm)
  target_link_libraries(voiceflow_coreml PRIVATE mini_runtime "-framework Foundation" "-framework CoreML")
  target_compile_options(voiceflow_coreml PRIVATE -fobjc-arc -Wall -Wextra -Wpedantic)
  set_target_properties(voiceflow_coreml PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)

  add_executable(voiceflow_ane_trace apps/voiceflow_ane_trace.mm)
  target_link_libraries(voiceflow_ane_trace PRIVATE mini_runtime "-framework Foundation" "-framework CoreML")
  target_compile_options(voiceflow_ane_trace PRIVATE -fobjc-arc -Wall -Wextra -Wpedantic)
  set_target_properties(voiceflow_ane_trace PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)

  add_executable(route_hush apps/route_hush.mm)
  target_link_libraries(route_hush PRIVATE mini_runtime "-framework Foundation")
  target_compile_options(route_hush PRIVATE -fobjc-arc -Wall -Wextra -Wpedantic)
  set_target_properties(route_hush PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)

  add_executable(route_matmul apps/route_matmul.mm)
  target_link_libraries(route_matmul PRIVATE mini_runtime "-framework Foundation" "-framework Accelerate")
  target_compile_options(route_matmul PRIVATE -fobjc-arc -Wall -Wextra -Wpedantic)
  set_target_properties(route_matmul PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)

  add_executable(mini_runtime_metal_demo apps/metal_demo.cpp)
  target_link_libraries(mini_runtime_metal_demo PRIVATE mini_runtime)
  set_target_properties(mini_runtime_metal_demo PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin
  )
  add_executable(hush_mic_demo apps/hush_mic_demo.mm)
  target_link_libraries(hush_mic_demo PRIVATE mini_runtime "-framework AVFoundation")
  target_compile_options(hush_mic_demo PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
  set_target_properties(hush_mic_demo PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
  add_executable(hush_mic_ui apps/hush_mic_ui.mm)
  set(HUSH_DEMO_AUDIO
    apps/resources/hush-demo-target.wav
    apps/resources/hush-demo-background.wav)
  set_source_files_properties(${HUSH_DEMO_AUDIO} PROPERTIES MACOSX_PACKAGE_LOCATION Resources)
  target_sources(hush_mic_ui PRIVATE ${HUSH_DEMO_AUDIO})
  target_link_libraries(hush_mic_ui PRIVATE mini_runtime "-framework AVFoundation" "-framework AppKit")
  target_compile_options(hush_mic_ui PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
  set_target_properties(hush_mic_ui PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin
    MACOSX_BUNDLE TRUE
    MACOSX_BUNDLE_INFO_PLIST ${PROJECT_SOURCE_DIR}/apps/HushMicUI-Info.plist)
  if(EXISTS "${HUSH_MODEL_BUNDLE_PATH}")
    add_custom_command(TARGET hush_mic_ui POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_BUNDLE_DIR:hush_mic_ui>/Contents/Resources"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${HUSH_MODEL_BUNDLE_PATH}"
        "$<TARGET_BUNDLE_DIR:hush_mic_ui>/Contents/Resources/hush-real-model.tar.gz")
  else()
    message(WARNING "HUSH_MODEL_BUNDLE_PATH does not exist; app will require HUSH_MODEL_BUNDLE at runtime")
  endif()
  add_custom_command(TARGET hush_mic_ui POST_BUILD
    COMMAND /usr/bin/codesign --force --sign -
      --identifier com.airuntime.hush-metal "$<TARGET_BUNDLE_DIR:hush_mic_ui>")
endif()

if(BUILD_TESTING)
  add_executable(voiceflow_quality tests/voiceflow_quality.cpp)
  target_link_libraries(voiceflow_quality PRIVATE mini_runtime)
  set_target_properties(voiceflow_quality PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
  add_executable(voiceflow_rtc_tests tests/voiceflow_rtc_tests.cpp)
  target_link_libraries(voiceflow_rtc_tests PRIVATE voiceflow_rtc_adapter)
  set_target_properties(voiceflow_rtc_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
  add_test(NAME voiceflow_rtc_tests COMMAND voiceflow_rtc_tests)
  if(APPLE AND VOICEFLOW_AGORA_HEADERS)
    add_executable(voiceflow_rtc_agora tests/voiceflow_rtc_agora.cpp)
    target_include_directories(voiceflow_rtc_agora SYSTEM PRIVATE "${VOICEFLOW_AGORA_HEADERS}")
    target_link_libraries(voiceflow_rtc_agora PRIVATE voiceflow_rtc_adapter)
    set_target_properties(voiceflow_rtc_agora PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
    add_test(NAME voiceflow_rtc_agora COMMAND voiceflow_rtc_agora)
  endif()
  if(APPLE)
    # Build the experimental state-only variant outside of production sources.
    set(vf_exp "${CMAKE_CURRENT_BINARY_DIR}/voiceflow-recovery")
    set(vf_sources "${vf_exp}/src/hush_session.cpp" "${vf_exp}/src/onnx_plan.cpp")
    set(vf_patch "${CMAKE_CURRENT_SOURCE_DIR}/docs/ahr-apple-evidence/state-only.patch")
    add_custom_command(OUTPUT ${vf_sources}
      COMMAND ${CMAKE_COMMAND} -E make_directory "${vf_exp}/src" "${vf_exp}/include/runtime"
      COMMAND ${CMAKE_COMMAND} -E copy src/hush_session.cpp src/onnx_plan.cpp "${vf_exp}/src/"
      COMMAND ${CMAKE_COMMAND} -E copy include/runtime/hush_session.h include/runtime/onnx_plan.h "${vf_exp}/include/runtime/"
      COMMAND /usr/bin/patch -d "${vf_exp}" -p1 -i "${vf_patch}"
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
      DEPENDS src/hush_session.cpp src/onnx_plan.cpp include/runtime/hush_session.h
              include/runtime/onnx_plan.h "${vf_patch}"
      VERBATIM)
    add_executable(voiceflow_recovery EXCLUDE_FROM_ALL tests/voiceflow_recovery.cpp ${vf_sources})
    target_include_directories(voiceflow_recovery BEFORE PRIVATE "${vf_exp}/include")
    target_link_libraries(voiceflow_recovery PRIVATE mini_runtime)
    set_target_properties(voiceflow_recovery PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
    add_executable(voiceflow_tests tests/voiceflow_tests.cpp)
    target_link_libraries(voiceflow_tests PRIVATE mini_runtime)
    set_target_properties(voiceflow_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
    if(EXISTS "${HUSH_MODEL_BUNDLE_PATH}")
      add_test(NAME voiceflow_tests COMMAND voiceflow_tests "${HUSH_MODEL_BUNDLE_PATH}"
        "${PROJECT_SOURCE_DIR}/apps/resources/hush-demo-target.wav"
        "${PROJECT_SOURCE_DIR}/apps/resources/hush-demo-background.wav")
    endif()
  endif()
  add_executable(mini_runtime_tests tests/runtime_tests.cpp)
  target_link_libraries(mini_runtime_tests PRIVATE mini_runtime)
  set_target_properties(mini_runtime_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin
  )
  add_test(NAME mini_runtime_tests COMMAND ${PROJECT_BINARY_DIR}/bin/mini_runtime_tests)
  if(APPLE)
    add_executable(influx_trace_probe tests/influx_trace_probe.cpp)
    target_link_libraries(influx_trace_probe PRIVATE mini_runtime)
    set_target_properties(influx_trace_probe PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
    add_executable(hush_reference_probe tests/hush_reference_probe.cpp)
    target_link_libraries(hush_reference_probe PRIVATE mini_runtime)
    set_target_properties(hush_reference_probe PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
    add_executable(hush_memory_tests tests/hush_memory_tests.mm)
    target_link_libraries(hush_memory_tests PRIVATE mini_runtime "-framework Foundation")
    target_compile_options(hush_memory_tests PRIVATE -fobjc-arc)
    set_target_properties(hush_memory_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)
    add_test(NAME hush_memory_tests COMMAND ${PROJECT_BINARY_DIR}/bin/hush_memory_tests)
    set_tests_properties(hush_memory_tests PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()
