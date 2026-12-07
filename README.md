# ChangeVF: Modeling Divergent Source Changes for Infrared–Visible Video Fusion

Jianpu Liu<sup>1</sup>, Yang Yang<sup>1, *</sup>, Fenglu Zhang<sup>1</sup>, Yue Lang<sup>2</sup>

<sup>1</sup> Tianjin University · <sup>2</sup> Hebei University of Technology · <sup>*</sup> Corresponding author

📄 [Paper](paper/ChangeVF.pdf) · 💻 [LaTeX source](paper/main.tex) · [Weights](weight/changevf.pth) · 🎬 [Full videos](#video-comparisons) · ⚙️ [Quick start](#quick-start)

Infrared and visible cameras can record different changes in the same scene. Illumination can change only in the visible stream, and a thermal change can be more prominent in infrared. **ChangeVF** models these changes to retain informative transitions and preserve temporal continuity in the fused video.

![Divergent infrared and visible source changes and consecutive fused outputs](assets/teaser.png)

## 💡 Method

<img src="assets/motivation.png" alt="ChangeVF motivation: divergent source changes, temporal change integration, and source-supported regulation" width="600">

**Fig. 2. Content and its temporal changes.** ChangeVF combines each source’s content with its coarse and detail changes, then regulates the temporal response of the fused video.

**Temporal change integration (TCI)** combines current features with adjacent changes at coarse and detail scales. Gated coarse change aggregation captures broad appearance variations. Signed detail response attention uses the direction of fine-scale changes to refine local structures. During training, **source-supported regulation (SSR)** uses both modalities to define a set of admissible fused changes in the velocity–acceleration space.

![ChangeVF architecture with gated coarse change aggregation and signed detail response attention](assets/method.png)

**Fig. 3. ChangeVF architecture.** GCCA aggregates coarse changes, and SDRA uses signed change affinities to refine current detail.

<img src="assets/source-supported-regulation.png" alt="Source-supported regulation replaces separate temporal targets with a shared response set" width="600">

**Fig. 4. From separate targets to a shared response set.** Responses outside the source-supported set receive a penalty based on their distance to the nearest point in the set.

## 📊 Results

### Fusion under divergent source changes

![Fig. 5. Qualitative comparison on HDO, VTMOT, M3SVD, and NOT-156](assets/fusion-comparison.png)

The HDO example shows how ChangeVF follows a visible illumination change while retaining infrared structures. In VTMOT, ChangeVF retains the moving rider during a pronounced infrared transition. Across the evaluated methods, ChangeVF ranks in the top two for both temporal metrics and first in SCD on each of the four datasets.

| Dataset | MS2R ↓ | feaCD ↓ | MI ↑ | MS-SSIM ↑ | SCD ↑ | VIF ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VTMOT | **0.3492** | **1.4038** | **2.5181** | 0.7229 | **1.6075** | **0.4443** |
| HDO | **0.2134** | 1.5448 | 2.1300 | 0.7087 | **1.5649** | 0.3331 |
| M3SVD | **0.1299** | 1.5562 | 2.6481 | 0.6356 | **1.7350** | 0.3759 |
| NOT-156 | 0.3632 | 1.3384 | 2.4305 | 0.7427 | **1.6399** | **0.4252** |

The table lists ChangeVF's scores. Bold marks the best value among the evaluated methods on each dataset.

<details>
<summary>Full quantitative comparison from the paper</summary>

![Table 1 from the paper, with all methods and fusion metrics](assets/fusion-table.png)

</details>

### Downstream object tracking

We use the same pretrained ARTrackV2-B-256 tracker for each fusion method on the official NOT-156 test split. All scores are percentages.

![Fig. 7. Predicted and ground-truth boxes across consecutive NOT-156 frames](assets/tracking-comparison.png)

| Fusion method | AUC ↑ | DP@20 ↑ | NP@0.2 ↑ | SR@0.5 ↑ | SR@0.75 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| TemCoCo | 49.53 | 59.02 | 53.67 | 57.00 | 38.73 |
| UniVF | 58.63 | 70.62 | 66.34 | 68.89 | 53.86 |
| CMVF | 59.03 | 71.61 | 66.35 | 69.11 | 52.48 |
| VideoFusion | 53.93 | 66.69 | 60.70 | 62.60 | 45.87 |
| SDMFusion | 59.69 | 72.40 | 66.90 | 70.05 | 52.35 |
| DRFusion | 60.52 | 73.05 | 67.50 | 70.36 | 54.08 |
| USCFNet | 49.48 | 59.88 | 54.82 | 57.45 | 39.40 |
| **ChangeVF** | **60.57** | **73.51** | **68.46** | **71.16** | **55.17** |

## Video comparisons

### Video fusion on VTMOT

The `photo-0310-28` sequence shows how the methods preserve a moving target and background details across consecutive frames. See frames `001028–001029` from Fig. 5 at about **0:01.5**.

▶ [Watch the full fusion comparison](assets/vtmot-fusion.mp4) · 300 frames · 12.5 s · MP4

[![Full-sequence preview of the VTMOT fusion comparison](assets/vtmot-fusion-preview.webp)](assets/vtmot-fusion.mp4)

### Object tracking on NOT-156

The `Bottle1` sequence starts with the person holding the bottle. The overlays report frame-wise IoU with the ground truth. See frames `000252–000255` from Fig. 7 at about **0:10.1**.

▶ [Watch the full tracking comparison](assets/not156-tracking.mp4) · 1,000 frames · 40 s · MP4

[![Full-sequence preview of the NOT-156 tracking comparison](assets/not156-tracking-preview.webp)](assets/not156-tracking.mp4)

Both previews span the full comparisons. The MP4s preserve the original frame rates.

## Quick start

Run the commands below from the root of the cloned repository. Use Python 3.12, PyTorch 2.4.0, and torchvision 0.19.0 with a compatible CUDA installation.

```bash
git clone https://github.com/liujianpu/ChangeVF.git
cd ChangeVF
pip install -r requirements.txt
```

The included checkpoint at `weight/changevf.pth` was trained on VTMOT for 20,000 iterations with seed 2027.

### Run the Figure 5 demo

The four demo cases include the source frames and reference outputs used in Fig. 5. Each case uses four frame pairs and predicts the two center frames. The demo also writes a pixel-level comparison with the bundled references.

```bash
python demo.py --gpu 0
```

Outputs appear in `output/demo/`.

### Prepare the datasets

Place the dataset archives (`VTMOT.zip`, `HDO.zip`, `M3SVD.zip`, and `NOT-156.zip`) in the `IVF/` subdirectory of your data root. Match the paths inside each archive to the frame lists under `data_split/IVF/`.

### Train from scratch

```bash
python train.py --data-root /path/to/data --gpu 0
```

Training uses the VTMOT training split. The default configuration uses seed 2027, 20,000 Adam iterations, a learning rate of `1e-4`, `128 × 128` crops, and an effective batch size of 32. Checkpoints are saved under `output/runs/ChangeVF/checkpoint/`.

### Test with the pretrained checkpoint

```bash
python infer.py --data-root /path/to/data --dataset HDO --gpu 0
```

Fused frames are saved under `output/frames/`. Select the test dataset with `--dataset` and optionally pass a different checkpoint with `--weights`.

### Compute fusion metrics

For MS2R, download the Spring-S optical-flow weights and save them as `checkpoint/Tartan-C-T-TSKH-spring540x960-S.pth`. The first feaCD run may download the pretrained ResNet-18 weights from torchvision. [VF-Bench checkpoint instructions](https://github.com/Zhaozixiang1228/VF-Bench)

```bash
python metrics.py --data-root /path/to/data --dataset HDO --gpu 0
```

Metric reports are saved under `output/metrics/`.

## Acknowledgments

We thank the authors of the compared methods for making their work available. [TemCoCo](https://github.com/Meiqi-Gong/TemCoCo) · [UniVF](https://github.com/Zhaozixiang1228/VF-Bench) · [CMVF](https://github.com/jianfeng0369/CMVF) · [VideoFusion](https://github.com/Linfeng-Tang/VideoFusion) · [SDMFusion](https://github.com/DandanYoung/SDMFusion) · [DRFusion](https://github.com/xhhaoyan/DRFusion) · [USCFNet](https://github.com/Zhaocheng1/ELVID)

Our implementation draws on UniVF, MAXIM, PolaFormer, and Restormer. [UniVF](https://github.com/Zhaozixiang1228/VF-Bench) · [MAXIM](https://github.com/google-research/maxim) · [PolaFormer](https://github.com/ZacharyMeng/PolaFormer) · [Restormer](https://github.com/swz30/Restormer)

## Citation

```bibtex
@misc{liu2026changevf,
  title  = {{ChangeVF}: Modeling Divergent Source Changes for Infrared--Visible Video Fusion},
  author = {Liu, Jianpu and Yang, Yang and Zhang, Fenglu and Lang, Yue},
  year   = {2026},
  note   = {Preprint}
}
```
