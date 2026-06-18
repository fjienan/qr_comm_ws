#include <MvCameraControl.h>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/u_int8_multi_array.hpp>

#include <array>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace std::chrono_literals;

namespace
{
constexpr size_t kPayloadSize = 32;

struct CameraDetection
{
  std::array<uint8_t, kPayloadSize> payload{};
  std::chrono::steady_clock::time_point last_detection_time{};
  bool valid{false};
};

std::optional<std::array<uint8_t, kPayloadSize>> decode_base64_payload(const std::string & input)
{
  static constexpr char alphabet[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::array<int, 256> lookup{};
  lookup.fill(-1);
  for (int i = 0; i < 64; ++i) {
    lookup[static_cast<unsigned char>(alphabet[i])] = i;
  }

  std::vector<uint8_t> output;
  output.reserve(kPayloadSize);
  uint32_t value = 0;
  int bits = 0;
  for (const unsigned char c : input) {
    if (std::isspace(c)) {
      continue;
    }
    if (c == '=') {
      break;
    }
    if (lookup[c] < 0) {
      return std::nullopt;
    }
    value = (value << 6) | static_cast<uint32_t>(lookup[c]);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      output.push_back(static_cast<uint8_t>((value >> bits) & 0xff));
      value &= bits == 0 ? 0 : (1u << bits) - 1;
    }
  }
  if (output.size() != kPayloadSize) {
    return std::nullopt;
  }

  std::array<uint8_t, kPayloadSize> result{};
  std::copy(output.begin(), output.end(), result.begin());
  return result;
}

std::string camera_name(const MV_CC_DEVICE_INFO & info)
{
  if (info.nTLayerType == MV_USB_DEVICE) {
    return reinterpret_cast<const char *>(info.SpecialInfo.stUsb3VInfo.chModelName);
  }
  if (info.nTLayerType == MV_GIGE_DEVICE) {
    return reinterpret_cast<const char *>(info.SpecialInfo.stGigEInfo.chModelName);
  }
  return "unknown";
}

std::string camera_serial(const MV_CC_DEVICE_INFO & info)
{
  if (info.nTLayerType == MV_USB_DEVICE) {
    return reinterpret_cast<const char *>(info.SpecialInfo.stUsb3VInfo.chSerialNumber);
  }
  if (info.nTLayerType == MV_GIGE_DEVICE) {
    return reinterpret_cast<const char *>(info.SpecialInfo.stGigEInfo.chSerialNumber);
  }
  return "unknown";
}

class Camera
{
public:
  Camera(
    size_t index, const MV_CC_DEVICE_INFO & info, double frame_rate_hz,
    unsigned int auto_brightness_target)
  : index_(index), name_(camera_name(info)), serial_(camera_serial(info))
  {
    check(MV_CC_CreateHandle(&handle_, &info), "create handle");
    try {
      check(MV_CC_OpenDevice(handle_, MV_ACCESS_Exclusive, 0), "open device");
      opened_ = true;
      check(MV_CC_SetEnumValue(handle_, "TriggerMode", MV_TRIGGER_MODE_OFF), "disable trigger");
      check(
        MV_CC_SetEnumValue(handle_, "ExposureAuto", MV_EXPOSURE_AUTO_MODE_CONTINUOUS),
        "enable continuous auto exposure");
      MVCC_INTVALUE brightness{};
      if (MV_CC_GetIntValue(handle_, "Brightness", &brightness) == MV_OK) {
        brightness_target_ = std::clamp(
          auto_brightness_target, brightness.nMin, brightness.nMax);
        check(MV_CC_SetIntValue(handle_, "Brightness", brightness_target_), "set auto brightness target");
        brightness_supported_ = true;
      }
      check(
        MV_CC_SetBoolValue(handle_, "AcquisitionFrameRateEnable", true),
        "enable frame-rate control");
      check(
        MV_CC_SetFloatValue(handle_, "AcquisitionFrameRate", static_cast<float>(frame_rate_hz)),
        "set camera frame rate");
      check(
        MV_CC_SetGrabStrategy(handle_, MV_GrabStrategy_LatestImagesOnly),
        "set latest-image grab strategy");
      check(MV_CC_StartGrabbing(handle_), "start grabbing");
      grabbing_ = true;
    } catch (...) {
      close();
      throw;
    }
  }

  ~Camera() {close();}

  Camera(const Camera &) = delete;
  Camera & operator=(const Camera &) = delete;

  size_t index() const {return index_;}
  const std::string & name() const {return name_;}
  const std::string & serial() const {return serial_;}
  bool brightness_supported() const {return brightness_supported_;}
  unsigned int brightness_target() const {return brightness_target_;}

  bool get_gray_frame(cv::Mat & gray)
  {
    MV_FRAME_OUT frame{};
    const int ret = MV_CC_GetImageBuffer(handle_, &frame, 1000);
    if (ret != MV_OK || frame.pBufAddr == nullptr) {
      return false;
    }

    const unsigned int width =
      frame.stFrameInfo.nExtendWidth != 0 ? frame.stFrameInfo.nExtendWidth : frame.stFrameInfo.nWidth;
    const unsigned int height =
      frame.stFrameInfo.nExtendHeight != 0 ? frame.stFrameInfo.nExtendHeight : frame.stFrameInfo.nHeight;
    bool success = false;

    if (frame.stFrameInfo.enPixelType == PixelType_Gvsp_Mono8) {
      cv::Mat view(height, width, CV_8UC1, frame.pBufAddr);
      view.copyTo(gray);
      success = true;
    } else {
      gray.create(height, width, CV_8UC1);
      MV_CC_PIXEL_CONVERT_PARAM_EX convert{};
      convert.nWidth = width;
      convert.nHeight = height;
      convert.enSrcPixelType = frame.stFrameInfo.enPixelType;
      convert.pSrcData = frame.pBufAddr;
      convert.nSrcDataLen = frame.stFrameInfo.nFrameLen;
      convert.enDstPixelType = PixelType_Gvsp_Mono8;
      convert.pDstBuffer = gray.data;
      convert.nDstBufferSize = width * height;
      success = MV_CC_ConvertPixelTypeEx(handle_, &convert) == MV_OK;
    }

    MV_CC_FreeImageBuffer(handle_, &frame);
    return success;
  }

private:
  static void check(int ret, const char * operation)
  {
    if (ret != MV_OK) {
      throw std::runtime_error(
              std::string(operation) + " failed: 0x" +
              [] (unsigned int value) {
                char buffer[16];
                std::snprintf(buffer, sizeof(buffer), "%08x", value);
                return std::string(buffer);
              }(static_cast<unsigned int>(ret)));
    }
  }

  void close()
  {
    if (handle_ == nullptr) {
      return;
    }
    if (grabbing_) {
      MV_CC_StopGrabbing(handle_);
      grabbing_ = false;
    }
    if (opened_) {
      MV_CC_CloseDevice(handle_);
      opened_ = false;
    }
    MV_CC_DestroyHandle(handle_);
    handle_ = nullptr;
  }

  size_t index_;
  std::string name_;
  std::string serial_;
  void * handle_{nullptr};
  bool opened_{false};
  bool grabbing_{false};
  bool brightness_supported_{false};
  unsigned int brightness_target_{0};
};
}  // namespace

class QrCommNode : public rclcpp::Node
{
public:
  QrCommNode()
  : Node("qr_comm_node")
  {
    publish_rate_hz_ = std::max(0.01, declare_parameter<double>("publish_rate_hz", 5.0));
    scan_rate_hz_ = std::max(0.1, declare_parameter<double>("scan_rate_hz", 5.0));
    camera_frame_rate_hz_ = std::max(
      scan_rate_hz_, declare_parameter<double>("camera_frame_rate_hz", 5.0));
    auto_brightness_target_ = static_cast<unsigned int>(
      std::max<int64_t>(0, declare_parameter<int64_t>("auto_brightness_target", 85)));
    detection_timeout_sec_ = std::max(
      0.0, declare_parameter<double>("detection_timeout_sec", 0.5));
    show_preview_ = declare_parameter<bool>("show_preview", true);
    const char * display = std::getenv("DISPLAY");
    preview_enabled_ = show_preview_ && display != nullptr && display[0] != '\0';
    if (show_preview_ && !preview_enabled_) {
      RCLCPP_INFO(get_logger(), "No DISPLAY available; preview disabled");
    }

    const int init_ret = MV_CC_Initialize();
    if (init_ret != MV_OK) {
      throw std::runtime_error("MV_CC_Initialize failed");
    }
    sdk_initialized_ = true;

    MV_CC_DEVICE_INFO_LIST devices{};
    const unsigned int transport_layers =
      MV_GIGE_DEVICE | MV_USB_DEVICE | MV_GENTL_GIGE_DEVICE |
      MV_GENTL_CAMERALINK_DEVICE | MV_GENTL_CXP_DEVICE | MV_GENTL_XOF_DEVICE;
    const int enum_ret = MV_CC_EnumDevicesEx2(
      transport_layers, &devices, "", SortMethod_SerialNumber);
    if (enum_ret != MV_OK || devices.nDeviceNum == 0) {
      throw std::runtime_error("no MVS cameras found");
    }
    RCLCPP_INFO(get_logger(), "MVS enumerated %u camera(s)", devices.nDeviceNum);
    detections_.resize(devices.nDeviceNum);

    for (unsigned int i = 0; i < devices.nDeviceNum; ++i) {
      RCLCPP_INFO(
        get_logger(), "Enumerated camera %u: %s, serial %s", i,
        camera_name(*devices.pDeviceInfo[i]).c_str(),
        camera_serial(*devices.pDeviceInfo[i]).c_str());
      try {
        cameras_.push_back(
          std::make_unique<Camera>(
            i, *devices.pDeviceInfo[i], camera_frame_rate_hz_, auto_brightness_target_));
        RCLCPP_INFO(
          get_logger(), "Opened camera %u: %s, serial %s", i,
          cameras_.back()->name().c_str(), cameras_.back()->serial().c_str());
        if (cameras_.back()->brightness_supported()) {
          RCLCPP_INFO(
            get_logger(), "Camera %u continuous auto exposure brightness target: %u",
            i, cameras_.back()->brightness_target());
        } else {
          RCLCPP_WARN(get_logger(), "Camera %u does not expose a writable Brightness node", i);
        }
      } catch (const std::exception & error) {
        RCLCPP_ERROR(get_logger(), "Failed to open camera %u: %s", i, error.what());
      }
    }
    if (cameras_.empty() || cameras_.front()->index() != 0) {
      throw std::runtime_error("camera 0 could not be opened");
    }

    publisher_ = create_publisher<std_msgs::msg::UInt8MultiArray>("/qr_comm/data", 10);
    timer_ = create_wall_timer(
      std::chrono::duration<double>(1.0 / publish_rate_hz_),
      std::bind(&QrCommNode::publish_latest, this));
    if (preview_enabled_) {
      preview_timer_ = create_wall_timer(40ms, std::bind(&QrCommNode::update_preview, this));
    }

    for (auto & camera : cameras_) {
      workers_.emplace_back(&QrCommNode::camera_loop, this, camera.get());
    }
  }

  ~QrCommNode() override
  {
    running_ = false;
    for (auto & worker : workers_) {
      if (worker.joinable()) {
        worker.join();
      }
    }
    cameras_.clear();
    if (preview_enabled_) {
      cv::destroyAllWindows();
    }
    if (sdk_initialized_) {
      MV_CC_Finalize();
    }
  }

private:
  void camera_loop(Camera * camera)
  {
    cv::QRCodeDetector detector;
    cv::Mat gray;
    const auto scan_period = std::chrono::duration<double>(1.0 / scan_rate_hz_);
    while (running_ && rclcpp::ok()) {
      const auto scan_started = std::chrono::steady_clock::now();
      if (!camera->get_gray_frame(gray)) {
        continue;
      }

      cv::Mat detected_points;
      std::string encoded;
      try {
        encoded = detector.detectAndDecode(gray, detected_points);
      } catch (const cv::Exception & error) {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 5000,
          "Camera %zu OpenCV QR detection failed on one frame: %s",
          camera->index(), error.what());
      }
      const bool detected = detected_points.total() == 4;
      if (camera->index() == 0 && preview_enabled_) {
        std::lock_guard<std::mutex> lock(preview_mutex_);
        preview_frame_ = gray.clone();
        preview_has_valid_qr_ = false;
        preview_qr_points_.clear();
        if (detected) {
          const auto * points = detected_points.ptr<cv::Point2f>();
          preview_qr_points_.assign(points, points + 4);
        }
      }
      if (encoded.empty()) {
      } else {
        const auto payload = decode_base64_payload(encoded);
        if (!payload) {
          RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 5000,
            "Camera %zu decoded a QR code, but it is not Base64 for exactly 32 bytes",
            camera->index());
        } else {
          if (camera->index() == 0) {
            std::lock_guard<std::mutex> preview_lock(preview_mutex_);
            preview_has_valid_qr_ = true;
          }
          std::lock_guard<std::mutex> lock(detections_mutex_);
          auto & detection = detections_.at(camera->index());
          const bool changed = !detection.valid || detection.payload != *payload;
          detection.payload = *payload;
          detection.valid = true;
          detection.last_detection_time = std::chrono::steady_clock::now();
          if (changed) {
            RCLCPP_INFO(
              get_logger(), "Camera %zu recognized a valid 32-byte QR payload", camera->index());
          }
        }
      }

      const auto elapsed = std::chrono::steady_clock::now() - scan_started;
      if (elapsed < scan_period) {
        std::this_thread::sleep_for(scan_period - elapsed);
      }
    }
  }

  void publish_latest()
  {
    std::array<uint8_t, kPayloadSize> payload{};
    int selected_camera = -1;
    {
      std::lock_guard<std::mutex> lock(detections_mutex_);
      const auto now = std::chrono::steady_clock::now();
      for (size_t i = 0; i < detections_.size(); ++i) {
        auto & detection = detections_[i];
        if (!detection.valid) {
          continue;
        }
        const double age_sec =
          std::chrono::duration<double>(now - detection.last_detection_time).count();
        if (age_sec > detection_timeout_sec_) {
          detection.valid = false;
          RCLCPP_INFO(
            get_logger(), "Camera %zu QR code lost for %.2f s", i, age_sec);
          continue;
        }
        if (selected_camera < 0) {
          selected_camera = static_cast<int>(i);
          payload = detection.payload;
        }
      }
      if (selected_camera < 0) {
        if (selected_camera_ >= 0) {
          RCLCPP_INFO(get_logger(), "No camera has a valid QR code; stopped publishing");
          selected_camera_ = -1;
        }
        return;
      }
      if (selected_camera_ != selected_camera) {
        RCLCPP_INFO(
          get_logger(), "Publishing QR payload from camera %d", selected_camera);
        selected_camera_ = selected_camera;
      }
    }
    std_msgs::msg::UInt8MultiArray message;
    message.data.assign(payload.begin(), payload.end());
    publisher_->publish(message);
  }

  void update_preview()
  {
    cv::Mat frame;
    bool has_valid_qr = false;
    std::vector<cv::Point2f> qr_points;
    {
      std::lock_guard<std::mutex> lock(preview_mutex_);
      if (preview_frame_.empty()) {
        return;
      }
      frame = preview_frame_.clone();
      has_valid_qr = preview_has_valid_qr_;
      qr_points = preview_qr_points_;
    }

    const cv::Scalar color = has_valid_qr ? cv::Scalar(255) : cv::Scalar(160);
    const std::string status = has_valid_qr ? "Valid 32-byte QR decoded" :
      (qr_points.empty() ? "Waiting for QR code" : "QR detected; decoding failed");
    if (qr_points.size() == 4) {
      for (size_t i = 0; i < qr_points.size(); ++i) {
        cv::line(frame, qr_points[i], qr_points[(i + 1) % qr_points.size()], color, 3);
      }
    }
    cv::putText(
      frame, status, cv::Point(20, 40), cv::FONT_HERSHEY_SIMPLEX, 0.9, color, 2,
      cv::LINE_AA);
    cv::imshow("qr_comm_node - camera 0", frame);
    cv::waitKey(1);
  }

  double publish_rate_hz_{5.0};
  double scan_rate_hz_{5.0};
  double camera_frame_rate_hz_{5.0};
  double detection_timeout_sec_{0.5};
  unsigned int auto_brightness_target_{85};
  bool show_preview_{true};
  bool preview_enabled_{false};
  bool sdk_initialized_{false};
  std::atomic<bool> running_{true};
  std::vector<std::unique_ptr<Camera>> cameras_;
  std::vector<std::thread> workers_;
  rclcpp::Publisher<std_msgs::msg::UInt8MultiArray>::SharedPtr publisher_;
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::TimerBase::SharedPtr preview_timer_;
  std::mutex detections_mutex_;
  std::vector<CameraDetection> detections_;
  int selected_camera_{-1};
  std::mutex preview_mutex_;
  cv::Mat preview_frame_;
  bool preview_has_valid_qr_{false};
  std::vector<cv::Point2f> preview_qr_points_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<QrCommNode>());
  } catch (const std::exception & error) {
    std::fprintf(stderr, "qr_comm_node: %s\n", error.what());
  }
  rclcpp::shutdown();
  return 0;
}
