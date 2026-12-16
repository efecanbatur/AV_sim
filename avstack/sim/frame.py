from collections import namedtuple

GroundTruth = namedtuple("GroundTruth", "x y yaw v yaw_rate")

ImuSample = namedtuple("ImuSample", "accel gyro compass")  
GnssSample = namedtuple("GnssSample", "lat lon")

SensorFrame = namedtuple(
    "SensorFrame",
    [
        "frame",        # simulator frame number
        "t",            # simulation time [s]
        "image",        # (H, W, 3) uint8 BGR, or None
        "lidar",        # (N, 4) float32 x, y, z, intensity in the LiDAR frame, or None
        "imu",          # ImuSample
        "gnss",         # GnssSample or None
        "wheel_speed",  # signed forward speed from wheel odometry [m/s]
        "gt",           # GroundTruth
        "speed_limit",  # posted limit at the ego position [m/s], None if unknown
    ],
    defaults=(None,),
)

StopLine = namedtuple("StopLine", "x y yaw is_stop state", defaults=(None,))

LaneInfo = namedtuple("LaneInfo", "width left_ok right_ok in_junction left_width right_width",
                      defaults=(None, None))

EgoGeometry = namedtuple(
    "EgoGeometry",
    "half_length half_width wheelbase front_axle rear_axle max_steer_rad",)
