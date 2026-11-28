# NeRF: Novel View Synthesis

A PyTorch re-implementation of Neural Radiance Fields (NeRF) for my CS 583 final project at Drexel University. This project reconstructs the synthetic Lego scene from RGB images and camera poses, then renders it from new viewpoints.

![Novel views of the Lego scene rendered by the trained NeRF](assets/orbit.gif)

## Results

After 200,000 training steps, the model achieved the following results across all 200 Lego test views:

| Metric | This implementation | Original NeRF |
| --- | ---: | ---: |
| PSNR ↑ | 31.45 dB | 32.54 dB |
| SSIM ↑ | 0.9618 | 0.961 |
| LPIPS ↓ | 0.0394 | 0.050 |
| Resolution | 400 × 400 | 800 × 800 |

These are the results reported in my final project report. The different evaluation resolutions mean the scores are not a direct comparison. Training took approximately two weeks using Google Colab, with checkpointing to resume interrupted sessions.

| 5,000 training steps | 200,000 training steps |
| :---: | :---: |
| ![Lego reconstruction at 5,000 steps](assets/validation_005000.png) | ![Lego reconstruction at 200,000 steps](assets/validation_200000.png) |

## Implementation

The pipeline generates camera rays, samples 3D points along each ray, and encodes their positions and viewing directions. Separate coarse and fine MLPs predict density and color, which are combined through differentiable volume rendering. Hierarchical sampling concentrates additional samples in regions that contribute most to each pixel.

| Setting | Value |
| --- | --- |
| Image resolution | 400 × 400 |
| Position encoding | 10 frequency bands, 63 features |
| Direction encoding | 4 frequency bands, 27 features |
| MLP | 8 position layers, 256 hidden units, skip connection |
| Samples per ray | 64 coarse + 128 additional fine |
| Near / far bounds | 2.0 / 6.0 |
| Optimizer | Adam |
| Initial learning rate | 5 × 10⁻⁴ |
| Training steps | 200,000 |

## Setup

```bash
git clone https://github.com/Ghady-Abboud/NeRF.git
cd NeRF/nerf
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download the synthetic Blender dataset linked in the [original NeRF repository](https://github.com/bmild/nerf#downloading-the-data), and place the extracted Lego scene in `nerf/lego/`:

```text
nerf/lego/
├── train/
├── val/
├── test/
├── transforms_train.json
├── transforms_val.json
└── transforms_test.json
```

The dataset, virtual environment, and generated outputs are excluded from version control. Trained checkpoints are not included. Commands below run from `nerf/` with the environment activated. CUDA is used when available; full training is computationally expensive.

## Train

```bash
python nerf.py train --data-dir lego --output outputs/lego
```

The defaults use the configuration above and 1,024 rays per step. Checkpoints and validation renders are saved every 5,000 steps. To reduce GPU memory use, lower `--ray-chunk`.

Resume an interrupted run, specifying the total target step count:

```bash
python nerf.py train --resume outputs/lego/checkpoint.pt \
  --output outputs/lego --steps 200000
```

## Evaluate

```bash
python nerf.py evaluate --checkpoint outputs/lego/checkpoint.pt \
  --data-dir lego --split test --output outputs/lego/test
```

Evaluation saves predicted images, per-view and mean PSNR/SSIM/LPIPS scores, and metric plots. It uses a white background and VGG-based LPIPS; the first evaluation downloads pretrained weights. Add `--max-images 5` for a quick check.

## Render an orbit

```bash
python nerf.py render --checkpoint outputs/lego/checkpoint.pt \
  --data-dir lego --frames 120 --gif --output outputs/lego/orbit
```

This saves PNG frames, camera poses, and a looping `orbit.gif`. Use `--elevation`, `--radius`, and `--fps` to adjust the animation.

## Code structure

| File | Purpose |
| --- | --- |
| `nerf/nerf.py` | Training, checkpointing, evaluation, and orbit rendering |
| `nerf/Nerf.py` | Coarse and fine network architecture |
| `nerf/DataLoader.py` | Images, camera poses, and resizing |
| `nerf/RayGenerator.py` | Camera ray generation |
| `nerf/PositionalEncoder.py` | Sinusoidal position and direction encoding |
| `nerf/StratifiedSampler.py` | Initial sampling along rays |
| `nerf/HierarchicalSampler.py` | Importance sampling from coarse rendering weights |
| `nerf/VolumeRenderer.py` | Differentiable color and density compositing |
| `nerf/tests/` | Sampling, rendering, and pipeline tests |

Run the tests from `nerf/`:

```bash
python -m unittest discover -s tests -v
```

## References and attribution

- Mildenhall et al., [NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis](https://arxiv.org/abs/2003.08934).
- [Original NeRF implementation and dataset](https://github.com/bmild/nerf).
- The Lego scene is based on a model by Heinzelnisse, licensed CC-BY-NC. See the [dataset attribution](docs/dataset-attribution.txt) for the original source and dataset notes.

Project by Ghady Abboud, Drexel University.
