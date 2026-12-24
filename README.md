# Structured Cross-Modal Bottleneck for Robust Active Speaker Detection

[![arXiv](https://img.shields.io/badge/arXiv-2612.26002-b31b1b.svg)](https://arxiv.org/abs/2612.26002)
[![Conference](https://img.shields.io/badge/AAAI-2027%20(Oral)-blue.svg)](https://arxiv.org/abs/2612.26002)
[![Project Page](https://img.shields.io/badge/Project-Page-green.svg)](https://jindl465.github.io/website/IBASD/)

Official PyTorch implementation of **"Structured Cross-Modal Bottleneck for Robust Active Speaker Detection"** (AAAI 2027, **Oral**).


**Jisoo Park\*, Jin Hong\*, Junseok Kwon†**

Department of Artificial Intelligence, Chung-Ang University

<sub>\* Equal contribution &nbsp; † Corresponding author</sub>

[[Paper]](https://arxiv.org/abs/2612.26002) [[Demo page]](https://jindl465.github.io/website/IBASD/)

## Overview

<p align="center">
  <img src="assets/motivation.png" width="100%" alt="Motivation: attention maps under lip occlusion, t-SNE of speaker-relevant and speaker-irrelevant features, and mAP under occlusion for six methods">
</p>

**Motivation.** (a) Conventional ASD models rely on lip-region shortcuts and fail under lip occlusion, whereas our model maintains attention to meaningful facial regions. (b) Our structured cross-modal Information Bottleneck separates speaker-relevant and speaker-irrelevant information through complementary mutual information constraints. (c) The resulting representations improve robustness to both lip-specific and random occlusions.

Active speaker detection (ASD) decides, for each visible face in a video, whether that person is speaking. Existing models lean heavily on lip motion, a shortcut that breaks down when the mouth is occluded, blurred, or seen from the side.

Instead of adding input modalities or a larger model, this work restructures the visual representation with an **information-bottleneck-based disentanglement** framework:

- **Disentangled visual encoder.** Visual features are split into a *speaker-relevant* part `z_rel` and a *speaker-irrelevant* part `z_irr`.
- **Three mutual information objectives** that follow the audio-visual structure of ASD:
  - maximize `I(z_rel; audio)`, so the relevant part carries the speech-synchronized cues,
  - minimize `I(z_irr; audio)`, so the irrelevant part is stripped of speech information,
  - minimize `I(z_rel; z_irr)`, so the two parts stay separated.
- **Random patch masking.** Spatial patches of the face crop, including the lip region, are randomly masked during training to suppress spatially localized shortcuts.

The method needs no extra supervision and no extra input modality. It is evaluated on AVA-ActiveSpeaker, Columbia, Talkies and WASD, and under occlusion and real-world corruption settings. See the paper for the full results.

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Overview of the method: masked face, disentangled visual encoder, relevant and irrelevant projectors, three mutual information terms, audio-visual fusion and Bi-GRU classifier">
</p>

**Overview of the method.** The visual encoder extracts `f_base` from randomly masked inputs, which is projected into `z_rel` and `z_irr`. The IB objective aligns `z_rel` with the audio embedding while suppressing speaker-irrelevant information. Dashed paths are training-only regularization of `f_base` through the projectors. Only `f_base` and the audio embedding are fused for ASD prediction.

## Qualitative results

In all clips, a green box marks a face predicted as speaking and a red box a face predicted as not speaking. The GIFs are silent; the original videos with audio are in [`assets/videos`](assets/videos).

### Comparison on Columbia

TalkNet (top left), Light-ASD (top right), LoCoNet (bottom left) and ours (bottom right) on the same Columbia clip. [[video with audio]](assets/videos/columbia_comparison.mp4)

<p align="center">
  <img src="assets/columbia_comparison.gif" width="100%" alt="Comparison of TalkNet, Light-ASD, LoCoNet and ours on a Columbia clip">
</p>

### Real-world videos

| WASD [[video]](assets/videos/wasd_demo.mp4) | Talkies [[video]](assets/videos/talkies_demo.mp4) |
| :---: | :---: |
| <img src="assets/wasd_demo.gif" width="100%" alt="Our result on a WASD clip"> | <img src="assets/talkies_demo.gif" width="100%" alt="Our result on a Talkies clip"> |

### Talking head detection

| Sample 1 [[video]](assets/videos/talking_head_sample1.mp4) | Sample 2 [[video]](assets/videos/talking_head_sample2.mp4) |
| :---: | :---: |
| <img src="assets/talking_head_sample1.gif" width="100%" alt="Talking head detection sample 1"> | <img src="assets/talking_head_sample2.gif" width="100%" alt="Talking head detection sample 2"> |

## Repository structure

```
.
├── train.py                 # Training / AVA evaluation entry point
├── ASD.py                   # Training and evaluation loops
├── loss.py                  # Classification losses and the MI-based disentanglement loss
├── dataLoader.py            # AVA-ActiveSpeaker data loading and augmentation
├── Columbia_test.py         # Columbia evaluation and inference on arbitrary videos
├── model/
│   ├── Model.py             # Full ASD model
│   ├── Encoder.py           # Audio encoder and disentangled visual encoder
│   └── Classifier.py        # Bidirectional GRU temporal backend
├── index.html               # Demo page (GitHub Pages)
├── assets/                  # Demo GIFs and videos used in this README and the demo page
└── utils/
    ├── tools.py                              # AVA download and preprocessing
    ├── occlude_lips.py                       # Landmark-based lip occlusion for robustness tests
    └── get_ava_active_speaker_performance.py # Official AVA mAP evaluation script
```

## Installation

```bash
git clone https://github.com/jindl465/IBASD.git
cd IBASD

conda create -n ibasd python=3.9 -y
conda activate ibasd

# Install PyTorch for your CUDA version first: https://pytorch.org/get-started/locally/
pip install torch torchvision

pip install numpy scipy pandas tqdm opencv-python python_speech_features \
            scikit-learn matplotlib seaborn wandb \
            dlib imutils scenedetect gdown youtube-dl
```

`ffmpeg` must also be available on your `PATH`. A CUDA-capable GPU is required.

Two extra files are needed, and neither is included in this repository:

- **dlib landmark model.** `utils/occlude_lips.py` is imported by `ASD.py`, so place [`shape_predictor_68_face_landmarks.dat`](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2) (unzipped) in the repository root before running any script.
- **S3FD face detector.** `Columbia_test.py` imports `model/faceDetector/s3fd`. Copy the `model/faceDetector` folder from [Light-ASD](https://github.com/Junhua-Liao/Light-ASD) or [TalkNet-ASD](https://github.com/TaoRuijie/TalkNet-ASD) into `model/`.

## Data preparation

### AVA-ActiveSpeaker

The following command downloads AVA-ActiveSpeaker and cuts the audio and face clips. It follows the TalkNet preprocessing pipeline.

```bash
python train.py --dataPathAVA AVADataPath --downloadAVA
```

The full pipeline needs about 302 GB and takes roughly two days, most of it for face cropping. After the clips are extracted you can delete `orig_videos` and `orig_audios`, which brings the footprint under 100 GB. The resulting layout is:

```
AVADataPath
├── clips_audios   # audio clips (train / val / test)
├── clips_videos   # face clips, one image per frame (train / val / test)
├── csv            # annotation and loader csv files
├── orig_audios    # audio tracks of the original movies
└── orig_videos    # original movies
```

## Training

```bash
python train.py \
    --dataPathAVA AVADataPath \
    --savePath exps/exp1 \
    --use_patch_masking
```

Checkpoints are saved to `exps/exp1/model/model_XXXX.model` every `--testInterval` epochs, and the per-epoch scores are appended to `exps/exp1/score.txt`. Training resumes automatically from the latest checkpoint found in `--savePath`.

Main options:

| Argument | Default | Description |
| --- | --- | --- |
| `--lr` | `0.001` | Learning rate |
| `--lrDecay` | `0.95` | Learning rate decay per epoch |
| `--maxEpoch` | `30` | Number of training epochs |
| `--batchSize` | `2000` | Dynamic batch size, in frames |
| `--savePath` | `exps/exp1` | Directory for checkpoints, scores and evaluation outputs |
| `--disentWeight` | `0.01` | Weight of the disentanglement loss |
| `--beta` | `1.0` | Weight of the `I(z_irr; audio)` term |
| `--gamma` | `0.1` | Weight of the `I(z_rel; z_irr)` term |
| `--use_patch_masking` | off | Enable random patch masking |
| `--mask_prob` | `0.3` | Probability of masking a sample |
| `--num_patches_range` | `1,4` | Range of the number of masked patches |
| `--patch_size_range` | `0.1,0.3` | Range of the patch size, as a fraction of the face crop |
| `--visualize_disentangle` | off | Save t-SNE plots of `z_rel` and `z_irr` |
| `--use_wandb` | off | Log to Weights & Biases (`--wandb_project`, `--wandb_name`) |

## Evaluation

### AVA-ActiveSpeaker

Place the checkpoint at `weight/best.model` and run:

```bash
python train.py --dataPathAVA AVADataPath --savePath exps/eval --evaluation
```

This reports mAP on the validation set using the official AVA evaluation script. Use `--evalDataType test` to write predictions for the test set. Add `--visualize_disentangle` to save t-SNE plots of the disentangled features under `exps/eval/visualizations`.

### Columbia ASD

```bash
python Columbia_test.py --evalCol --colSavePath colDataPath --pretrainModel weight/best.model
```

The first run downloads the Columbia video and labels, then runs scene detection, face detection and face tracking. This is a one-time step that takes about 1.5 hours and 20 GB. Per-speaker accuracy and F1 and the average F1 are printed at the end. To re-evaluate another checkpoint on the already preprocessed data:

```bash
python Columbia_test.py --evalCol --col_eval_only --colSavePath colDataPath --pretrainModel weight/best.model
```

### Lip-occlusion robustness

`utils/occlude_lips.py` masks the mouth region using dlib 68-point landmarks. To evaluate under lip occlusion, apply `occlude_lips_with_landmark` to the visual input in `ASD.evaluate_network` (see the commented line in [`ASD.py`](ASD.py)).

## Inference on your own video

Put the video at `demo/<name>.mp4` (any format readable by `ffmpeg`) and run:

```bash
python Columbia_test.py --videoName <name> --videoFolder demo --pretrainModel weight/best.model
```

The result is written to `demo/<name>/pyavi/video_out.avi`. Each tracked face is drawn with a green box when the person is speaking and a red box otherwise.

## Pretrained models

Pretrained weights will be released soon.
<!-- TODO: add the checkpoint link and place it under weight/best.model -->

## Demo page

The demo page, with the qualitative results as videos with audio, is at <https://jindl465.github.io/website/IBASD/>. Its source is [`index.html`](index.html) in this repository, served with GitHub Pages.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{park2027structured,
  title     = {Structured Cross-Modal Bottleneck for Robust Active Speaker Detection},
  author    = {Park, Jisoo and Hong, Jin and Kwon, Junseok},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

This codebase builds on [Light-ASD](https://github.com/Junhua-Liao/Light-ASD) and [TalkNet-ASD](https://github.com/TaoRuijie/TalkNet-ASD). The Columbia preprocessing follows [syncnet_python](https://github.com/joonson/syncnet_python). We thank the authors for releasing their code.
