# Third-Party Notices

FreeDirector source code is licensed under [Apache-2.0](LICENSE). Model weights,
external model repositories, and media assets are distributed separately under
their respective licenses.

## Video Generation & Kernels

| Component | Notes | License |
| --- | --- | --- |
| [OpenVDN / VDN-H3](https://github.com/OpenVDN/vdn-minimax-h3) | 8-step video generation backbone, layout, attention, and Diffusers patches | [Apache-2.0](https://github.com/OpenVDN/vdn-minimax-h3/blob/main/LICENSE) (code) / [Model License](https://huggingface.co/OpenVDN/vdn-minimax-h3/blob/main/LICENSE) (weights) |
| [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | Base video transformer, VAE, audio VAE, and text encoder weights | [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) |
| [FreeVideo](https://github.com/FlashML-org/FreeVideo) | Lightweight frame preview decoder (`frame_preview_decoder.py` and H3-derived preview weights) | [Apache-2.0](https://github.com/FlashML-org/FreeVideo/blob/main/LICENSE) (code) / [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) (H3-derived preview weights) |
| [FlashLib](https://pypi.org/project/flashlib/0.4.0/) | Numerical kernels (`flashlib==0.4.0`) | Apache-2.0 |
| [Diffusers](https://github.com/huggingface/diffusers) | Upstream base for VDN-H3 modular pipeline patches | [Apache-2.0](https://github.com/huggingface/diffusers/blob/main/LICENSE) |

## Detection, Segmentation, Motion & Pose

| Component | Notes | License |
| --- | --- | --- |
| [Grounding DINO Base](https://huggingface.co/IDEA-Research/grounding-dino-base) | Open-vocabulary object detection | Apache-2.0 |
| [SAM 3.1](https://huggingface.co/facebook/sam3.1) / [facebookresearch/sam3](https://github.com/facebookresearch/sam3) | Default segmenter and multiplex video tracker; local setup patches address [PR #543](https://github.com/facebookresearch/sam3/pull/543) and refined-frame tracking | [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE) |
| [SAM 2.1 Hiera Large](https://huggingface.co/facebook/sam2.1-hiera-large) | Optional open-weight segmenter (`FREEDIRECTOR_SEGMENTER=sam2.1`) | Apache-2.0 |
| [Torchvision RAFT Large](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.optical_flow.raft_large.html) | Optional optical flow estimator | BSD-3-Clause (Torchvision code; see upstream model card for pretrained weight terms) |
| [RTMW-x](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) & [rtmlib](https://github.com/Tau-J/rtmlib) | Optional CPU keypoint/pose estimator | Apache-2.0 (MMPose / rtmlib code; see upstream model cards for pretrained ONNX weights) |

## Media & Fonts

| Component | Notes | License |
| --- | --- | --- |
| [PyAV](https://github.com/PyAV-Org/PyAV) & [FFmpeg](https://ffmpeg.org/legal.html) | Video/audio decoding, encoding, and muxing | BSD-3-Clause / LGPL or GPL (depends on FFmpeg build) |
| [DejaVu Fonts](https://github.com/dejavu-fonts/dejavu-fonts) | Optional contact-sheet label font (`DejaVuSans.ttf`) | [DejaVu License](https://github.com/dejavu-fonts/dejavu-fonts/blob/main/LICENSE) |
