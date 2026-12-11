cmake_minimum_required(VERSION 3.16)
project(valera_h1_gestures LANGUAGES CXX)

find_package(Threads REQUIRED)
find_package(unitree_sdk2 CONFIG QUIET HINTS /opt/unitree_robotics)
if(NOT unitree_sdk2_FOUND)
    set(UNITREE_SDK2_SOURCE "$ENV{HOME}/unitree_sdk2" CACHE PATH "Unitree SDK2 checkout")
    set(BUILD_EXAMPLES OFF CACHE BOOL "Build Unitree SDK examples")
    add_subdirectory("${UNITREE_SDK2_SOURCE}" sdk EXCLUDE_FROM_ALL)
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(clips "${CMAKE_CURRENT_BINARY_DIR}/speech_clips.inc")
add_custom_command(OUTPUT "${clips}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/build_clips.py" "${clips}"
    DEPENDS build_clips.py zdravstvuyte.csv invitation.csv VERBATIM)
add_executable(h1_point h1_point.cpp "${clips}")
target_include_directories(h1_point PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(h1_point PRIVATE cxx_std_17)
target_link_libraries(h1_point PRIVATE unitree_sdk2)
