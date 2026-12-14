cmake_minimum_required(VERSION 3.16)
project(vse_ekf CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

add_library(vse_ekf src/ekf.cpp src/replay_io.cpp)
target_include_directories(vse_ekf PUBLIC include)
target_link_libraries(vse_ekf PUBLIC Eigen3::Eigen)

add_executable(ekf_replay tools/ekf_replay.cpp)
target_link_libraries(ekf_replay vse_ekf)

enable_testing()
find_package(GTest REQUIRED)
add_executable(test_ekf test/test_ekf.cpp)
target_link_libraries(test_ekf vse_ekf GTest::gtest GTest::gtest_main)
target_compile_definitions(test_ekf PRIVATE VSE_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/data")
add_test(NAME test_ekf COMMAND test_ekf)
