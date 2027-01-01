# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""A person's body joints in a frame: RTMW-x (OpenMMLab mmpose, Apache-2.0; 133 COCO-WholeBody keypoints, top-down from
the person's box) through rtmlib on onnxruntime's CPU. Both, with OpenCV, are optional (pip install freedirector[pose]), and
the model's end2end.onnx goes in paths.POSE; without them `available()` is False and the motion check reads outlines."""
import functools
import os

from freedirector.runtime import paths

MODEL = os.path.join(paths.POSE, "end2end.onnx")   # rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122's
BODY = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow",
        "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
        "right_ankle")                             # COCO's 17 body points, the first of the 133
JOINTS = (0,) + tuple(range(5, 17))                # a pose's joints: the nose, shoulders, elbows, wrists, hips, knees,
                                                   # ankles (the eyes and ears add nothing to how a body moves)
CONF = 2.257   # a confident joint's score: RTMW-x's are SimCC's raw peaks, so 0.3 (DWPose's threshold on its 0..1
               # scale) of a confident joint's


def available():
    """Whether the model and the packages it runs on are here (imported: an installed OpenCV can still fail to load)."""
    try:
        import cv2, onnxruntime, rtmlib  # noqa: F401, E401
    except ImportError:
        return False
    return os.path.exists(MODEL)


@functools.lru_cache(1)
def _model():
    from rtmlib import RTMPose
    return RTMPose(MODEL, model_input_size=(288, 384), backend="onnxruntime", device="cpu")


def joints(frame, box):
    """(keypoints [133, 2] in px, scores [133]) of the person in `box` [x0, y0, x1, y1] px of an RGB frame (the model's
    own pipeline takes RGB; rtmlib pads the box by 1.25)."""
    k, s = _model()(frame, bboxes=[box])
    return k[0], s[0]
