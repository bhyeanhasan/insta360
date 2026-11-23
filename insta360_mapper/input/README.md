One folder per place/recording. The folder name is the map id.

    input/<id>/
        rosbag/                      the Insta360 recording: ROS2 bag folder (metadata.yaml + .db3/.mcap)
                                     -- or a single ROS1 *.bag
        <anything>.yaml              the camera's Kalibr calibration (camchain-imucam: cam0 + cam1
                                     with intrinsics, distortion and T_cam_imu). Calibrate each
                                     Insta360 unit ONCE and copy the same file into every input folder.
        <anything>.tum   (optional)  a reference trajectory (e.g. survey/LiDAR ground truth). If present,
                                     the map is scored against it. Never used to build the map.

Then:  python build_map.py --id <id>
