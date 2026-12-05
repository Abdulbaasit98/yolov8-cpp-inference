cmake_minimum_required(VERSION 3.16)
project(yolov8_cpp_inference LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Dependency-free core: letterbox, tensor fill, decode, NMS.
add_library(yolo_core src/yolo_core.cpp)
target_include_directories(yolo_core PUBLIC include)
target_compile_options(yolo_core PRIVATE -Wall -Wextra)

add_executable(test_core tests/test_core.cpp)
target_link_libraries(test_core PRIVATE yolo_core)

# The inference app needs OpenCV and an ONNX Runtime package (CPU or GPU build).
option(BUILD_APP "Build yolo_infer (needs OpenCV and ONNX Runtime)" ON)
if(BUILD_APP)
  find_package(OpenCV COMPONENTS core imgproc imgcodecs)
  set(ORT_DIR "" CACHE PATH "ONNX Runtime package root containing include/ and lib/")
  find_path(ORT_INCLUDE onnxruntime_cxx_api.h HINTS ${ORT_DIR}/include)
  find_library(ORT_LIB onnxruntime HINTS ${ORT_DIR}/lib)
  if(NOT OpenCV_FOUND OR NOT ORT_INCLUDE OR NOT ORT_LIB)
    message(WARNING "yolo_infer skipped: OpenCV found=${OpenCV_FOUND}, ORT include=${ORT_INCLUDE}, ORT lib=${ORT_LIB}. Install libopencv-dev and pass -DORT_DIR=<onnxruntime package>.")
    return()
  endif()
  add_executable(yolo_infer src/main.cpp)
  target_include_directories(yolo_infer PRIVATE ${ORT_INCLUDE} ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(yolo_infer PRIVATE yolo_core ${OpenCV_LIBS} ${ORT_LIB})
  get_filename_component(ORT_LIB_DIR ${ORT_LIB} DIRECTORY)
  set_target_properties(yolo_infer PROPERTIES BUILD_RPATH ${ORT_LIB_DIR})
endif()
