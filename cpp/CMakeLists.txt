cmake_minimum_required(VERSION 3.16)
project(g1_cpp_transport LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "Unitree SDK2 requires Linux x86_64 or aarch64 for the native bridge")
endif()
if(NOT EXISTS "${UNITREE_SDK2_ROOT}/include/unitree/idl/hg/LowCmd_.hpp")
  message(FATAL_ERROR "Set UNITREE_SDK2_ROOT to a unitree_sdk2 checkout")
endif()
set(SDK_LIB "${UNITREE_SDK2_ROOT}/lib/${CMAKE_SYSTEM_PROCESSOR}")
set(DDS_LIB "${UNITREE_SDK2_ROOT}/thirdparty/lib/${CMAKE_SYSTEM_PROCESSOR}")
foreach(lib "${SDK_LIB}/libunitree_sdk2.a" "${DDS_LIB}/libddscxx.so" "${DDS_LIB}/libddsc.so")
  if(NOT EXISTS "${lib}")
    message(FATAL_ERROR "Missing SDK2 library for ${CMAKE_SYSTEM_PROCESSOR}: ${lib}")
  endif()
endforeach()
find_package(Threads REQUIRED)
add_executable(g1_bridge g1_bridge.cpp)
target_include_directories(g1_bridge PRIVATE
  "${UNITREE_SDK2_ROOT}/include"
  "${UNITREE_SDK2_ROOT}/thirdparty/include"
  "${UNITREE_SDK2_ROOT}/thirdparty/include/ddscxx")
target_link_libraries(g1_bridge PRIVATE
  "${SDK_LIB}/libunitree_sdk2.a" "${DDS_LIB}/libddscxx.so"
  "${DDS_LIB}/libddsc.so" Threads::Threads rt)
# Use the SDK's matching DDS pair, including indirect dependencies, not /usr/local's.
target_link_options(g1_bridge PRIVATE "-Wl,--disable-new-dtags")
set_target_properties(g1_bridge PROPERTIES BUILD_RPATH "${DDS_LIB}")
target_compile_options(g1_bridge PRIVATE -Wall -Wextra -Wno-unused-parameter)
