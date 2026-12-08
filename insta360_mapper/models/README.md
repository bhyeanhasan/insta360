`human_segmentation_pphumanseg_2023mar.onnx` -- PP-HumanSeg (PaddleSeg), person segmentation,
from the OpenCV model zoo (github.com/opencv/opencv_zoo, models/human_segmentation_pphumanseg).
License: Apache-2.0. Used by pipeline/insta360/make_views.py to mask people (including the
person holding the camera) so their keypoints never enter the map. Run with onnxruntime.
