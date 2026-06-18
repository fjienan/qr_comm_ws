cmake_minimum_required(VERSION 3.8)
project(qr_comm)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core highgui imgproc objdetect)

add_executable(qr_comm_node src/qr_comm_node.cpp)
target_compile_features(qr_comm_node PUBLIC cxx_std_17)
target_include_directories(qr_comm_node PRIVATE /opt/MVS/include)
target_link_directories(qr_comm_node PRIVATE /opt/MVS/lib/aarch64)
target_link_libraries(qr_comm_node MvCameraControl ${OpenCV_LIBS})
ament_target_dependencies(qr_comm_node rclcpp std_msgs)

set_target_properties(qr_comm_node PROPERTIES
  INSTALL_RPATH "/opt/MVS/lib/aarch64"
)

install(TARGETS qr_comm_node DESTINATION lib/${PROJECT_NAME})

ament_package()
