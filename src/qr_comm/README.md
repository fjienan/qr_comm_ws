# qr_comm

`qr_comm_node` opens all HIKROBOT MVS cameras and scans QR codes on every camera.
It publishes the lowest-index camera with a currently valid payload: camera 0
has priority, camera 1 is used when camera 0 has no valid QR code, and so on.

Detection and decoding always run on the original full-resolution camera frame.

The QR code must contain the Base64 representation of exactly 32 bytes.
The decoded bytes are published at 5 Hz on:

```text
/qr_comm/data  std_msgs/msg/UInt8MultiArray
```

Run:

```bash
source /opt/ros/jazzy/setup.bash
source /home/radxa/qr_comm_ws/install/setup.bash
ros2 run qr_comm qr_comm_node
```

Parameters:

- `publish_rate_hz`: rate for repeatedly publishing the latest valid payload; default `5.0`
- `scan_rate_hz`: QR decode attempts per second per camera; default `5.0`
- `camera_frame_rate_hz`: MVS camera acquisition rate used by this node; default `5.0`
- `auto_brightness_target`: target used by continuous auto exposure; default `85`
- `detection_timeout_sec`: stop publishing if camera 0 has not recognized a valid QR code for this duration; default `0.5`
- `show_preview`: show camera 0 in an OpenCV window when `DISPLAY` is available; default `true`

A test QR containing byte values `0..31` is available at:

```text
/home/radxa/qr_comm_test_0_to_31.png
```
