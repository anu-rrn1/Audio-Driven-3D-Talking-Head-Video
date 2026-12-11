# Audio-Driven-3D-Talking-Head-Video

Given a 3D face mesh of a person, a few photos of them and a speech recording, the system produces a video of a
relightable 3D Gaussian head that speaks the audio.

The system is a FLAME-based pipeline.

## Method overview

```
 01 synthetic test inputs: identity mesh + 4 photos with ground truth (skin, pink lips, eyes)
                                                        │
 identity mesh ──► 02 registration to FLAME ──► rigged identity + mouth region + cavity/teeth/tongue
                                                        │
                    03 lip point cloud  P = B·V  ◄───────┤   (points ⇄ mesh by Laplacian editing)
                                                        │
 VOCASET ──► 04a PCA motion basis ──► 04b Audio2Motion ──► 04c articulation gain
                                                        │
 1-5 photos ──► 05 landmark fit (pose, expression, jaw) + albedo / SH lighting
                                                        │
                    06 mesh-rigged Gaussian avatar ◄────┘
                                                        │
 speech audio ──────────────────────────────► 07 audio → 3D motion → rendered video
```

## Repository layout

```
tinypt/                    library
  geometry/                mesh.py, point_cloud.py, registration.py, mouth.py
  flame/                   model.py (FLAME in PyTorch), landmarks.py (MediaPipe embedding)
  audio/                   features.py, audio2motion.py (network), vocaset.py (motion dataset)
  rendering/               rasterizer.py, splatting.py, gaussian_avatar.py
  visualization.py, subtitles.py, metrics.py, io_utils.py, config.py
scripts/flame_pipeline/    steps 01-07 of the pipeline
configs/default.yaml       all hyper-parameters
notebooks/                 Kaggle GPU training of step 4b (v1, v2; steps 04c and 07 use v1)
tests/test_geometry.py     unit checks of the geometry and FLAME code
outputs/                   results of every step (figures, metrics, videos)
data/                      inputs and intermediate files
```

Each script reads its inputs from `data/` (or an earlier step's outputs), writes
intermediate arrays to `data/identity/`, and writes figures, metrics
and videos to `outputs/flame_pipeline/<step>/`.

## Setup

Python 3.10 or 3.11.

```bash
python -m venv .venv
.venv\Scripts\activate                # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python tests/test_geometry.py         # needs no external data
```

External data (free registration, not redistributable):

- FLAME 2020 from https://flame.is.tue.mpg.de: put `generic_model.pkl` in `data/flame/`.
  `FLAME_masks.pkl` is optional; without it the lip region is derived from the mouth-hole
  boundary of the template.
- VOCASET from https://voca.is.tue.mpg.de, for steps 4a-4c and 7: put it in `data/vocaset/`.

## Running

```bash
python run_pipeline.py                         # all steps of the FLAME pipeline
python run_pipeline.py --from 05               # resume from step 05
```

Single steps run as scripts, e.g. `python scripts/flame_pipeline/07_generate_video.py --wav speech.wav`.
To use real inputs, pass your own mesh to step 02 (`--mesh face.obj`) and a photo folder to
step 05 (`--photos <folder>`). Step 4b is best trained on a GPU with one of the notebooks.

## Evaluation

This project was built on a CPU-only laptop; only the Audio2Motion training of step 4b
was run on a free Kaggle GPU. The current version is a working
starting point, and I am trying to improve it step by step against the evaluation parameters below.

Evaluation uses the synthetic identity of step 01 and the unseen VOCASET test speakers.
Each step writes its figures and metrics to `outputs/`. Errors (mm, px, degrees, radians) are
better when lower; PSNR, SSIM and correlation are better when higher.

| Step | Evaluation parameters | Compared against |
|---|---|---|
| 02-03 Geometry | Face count and boundary loops after mouth refinement; number of teeth and mouth pixels showing through the skin (should be 0); mean vertex error of the mouth rebuilt from the lip point cloud | Jaw rig alone |
| 4a Motion representation | Mean worst-lip-vertex error on the test speakers | No motion; FLAME with 100 expression parameters |
| 4b-4c Audio to motion | Lip vertex error (LVE); jaw-mode correlation; lip-gap variation relative to the recording | Zero motion; mean pose |
| 05 Photo fitting | Landmark error (px and % of inter-ocular distance); head rotation and jaw-opening error against the ground truth; lip-motion error; leave-one-photo-out PSNR | Landmark-only start (PnP); neutral mouth; baked colour average |
| 06 Gaussian avatar | PSNR and SSIM on the held-out photo | Textured mesh under the same protocol |
| 07 Generation | LVE and lip-gap correlation with the recording on test-speaker sentences | Mean pose |

What the main parameters mean:

- **LVE (lip vertex error)**: in every frame, the largest distance between a predicted lip
  point and the recorded one, averaged over frames. The standard lip-sync measure of VOCA
  and FaceFormer.
- **Jaw-mode / lip-gap correlation**: whether the mouth opens and closes at the same moments
  as in the recording (1 = perfectly in step).
- **Lip-gap variation**: how much the predicted mouth opening moves compared with the
  recording (1 = as much as the real speaker).
- **Landmark error**: distance between the face landmarks MediaPipe detects in a photo and
  the same points on the fitted 3D head.
- **PSNR / SSIM**: how closely a render matches a real photo, pixel by pixel (PSNR, in dB)
  and in structure (SSIM, 1 = identical). Measured on a photo that was not used for training.

## Results

All results come from the synthetic identity of step 01 and the unseen VOCASET test speakers.
Figures and full metrics are in `outputs/`.

| Step | Parameter | Result | Compared against |
|---|---|---|---|
| 02 Geometry | Teeth; mouth pixels showing through the skin | 28 teeth (with gums and tongue); 0 px | - |
| 03 Lip point cloud | Mean vertex error of the mouth rebuilt from the cloud | 0.38 mm | Jaw rig alone: 6.56 mm |
| 4a Motion representation | Mean worst-lip-vertex error (PCA, 128 components) | 0.81 mm | No motion: 6.85 mm; FLAME-100: 3.35 mm |
| 4b Audio to motion (v1) | LVE on the test speakers; jaw-mode correlation | 4.89 mm; 0.65 | Mean pose: 5.71 mm; zero motion: 6.73 mm |
| 4b Audio to motion (v2) | LVE on the test speakers; jaw-mode correlation | 4.93 mm; 0.68 | Mean pose: 5.71 mm |
| 4c Articulation gain (1.62) | Lip-gap variation; LVE | 0.76 (0.47 without gain); 5.04 mm (4.96 mm without) | Recording: 1.0 |
| 05 Photo fitting | Landmark error | 2.27 px (1.68 % of inter-ocular distance) | PnP start: 3.88 px |
| 05 Photo fitting | Head rotation error; jaw-opening error | 2.75°; 0.024 rad | - |
| 05 Photo fitting | Lip-motion error | 2.07 mm | Neutral mouth: 6.85 mm |
| 05 Photo fitting | Leave-one-photo-out PSNR | 24.36 dB | Baked colour average: 20.48 dB |
| 06 Gaussian avatar | PSNR / SSIM on the held-out photo | 27.83 dB / 0.956 | Textured mesh: 26.23 dB / 0.956 |
| 07 Generation | LVE; lip-gap correlation | 5.59 mm; 0.64 | Mean pose: 6.38 mm |
| 07 Generation | Render time | about 1 s per frame (CPU, 256 px) | - |

## Limitations

- Evaluation of the photo and avatar steps uses a synthetic identity; real scans and photos
  go through the same code but have not been evaluated quantitatively.
- The audio model is trained on 8 VOCASET speakers and under-articulates on unseen speakers.
- The synthetic photos show no teeth (the open mouth is a dark gap). The teeth, gums, tongue
  and mouth cavity are therefore modelled geometry with fixed colours, not learned from the
  photos, and the inside of the mouth is left out of the step-06 training loss.
- Lip sync is measured on the 3D mesh (LVE); image-based lip-sync scores (SyncNet LSE-C /
  LSE-D) are not computed.
- Rendering runs on the CPU at 256 × 256 pixels (about 1 s per frame).

## References

[1] Y. Xie, T. Feng, X. Zhang, X. Luo, Z. Guo, W. Yu, H. Chang, F. Ma and F. R. Yu.
    *PointTalk: Audio-Driven Dynamic Lip Point Cloud for 3D Gaussian-based Talking Head
    Synthesis.* Proceedings of the AAAI Conference on Artificial Intelligence, 39(8),
    8753-8761, 2025. [arXiv:2412.08504](https://arxiv.org/abs/2412.08504)
