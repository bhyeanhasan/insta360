One folder per place/recording. The folder name is the map id.

    input/<id>/
        recording.insv               EITHER the raw Insta360 file, straight off the camera's card
                                     (any name ending in .insv; X3/X4/X5-style single file with both lenses)
        rosbag/                      OR a ROS recording: ROS2 bag folder (metadata.yaml + .db3/.mcap)
                                     or a single ROS1 *.bag
        <anything>.yaml              the camera's Kalibr calibration (camchain-imucam: cam0 + cam1 with
                                     intrinsics, distortion and T_cam_imu).
                                       REQUIRED for a ROS bag.
                                       OPTIONAL for .insv: without it the calibration is automatic
                                       (Insta360's factory lens values stored in the file + the IMU
                                       rotation measured from the recording itself).
        <anything>.tum   (optional)  a reference trajectory (e.g. survey/LiDAR ground truth). If present,
                                     the map is scored against it. Never used to build the map.

Then:  python build_map.py --id <id>
