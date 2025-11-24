# TEMPO: Multi-View Pose Estimation (Custom Sequence 160906_ian2)

This README targets running the demo on your collected Panoptic-format sequence:
data/panoptic/160906_ian2
Do NOT use or reference data/panoptic/160906_ian2_1.

## 1. Conda Environment (tempo_v0)

Reproduce (optional; you already have it). Minimal core dependencies taken from `conda list`:

```
Python 3.10.18
pytorch 1.13.1 py3.10_cuda11.7_cudnn8.5.0_0
torchvision 0.14.1 py310_cu117
torchaudio 0.13.1
mmcv-full 1.7.0
mmpose 0.28.1 (dev)
numpy 1.23.5
opencv-python 4.12.0.88
scipy 1.15.3
matplotlib 3.10.6
tensorboard 2.19.0
```

Create (if needed):
```
conda create -n tempo_v0 python=3.10
conda activate tempo_v0
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.13.1 --index-url https://download.pytorch.org/whl/cu117
pip install mmcv-full==1.7.0
pip install mmpose==0.28.1
pip install opencv-python matplotlib addict json-tricks cython scipy shapely tqdm
```

(If build errors: install CUDA toolkit dev libs or use prebuilt wheels.)

## 2. Repository Layout

Ensure your repo root has:
```
.
├── demo.py
├── tempo/ (library code)
├── configs/panoptic/demo_config_test_1.py
├── checkpoints/
│   └── resnet_50_deconv.pth.tar        (Panoptic-pretrained backbone)
├── tools/
│   └── merge.py                        (optional extrinsics merger)
└── data/panoptic/160906_ian2/
    ├── hdImgs/
    │   ├── 00_00/   (RGB frames)
    │   └── 00_01/
    ├── hdPose3d_stage1_coco19/         (per-frame body3DScene_xxx.json)
    └── calibration_160906_ian2.json
```

Notes:
- Directory names must match exactly (`160906_ian2`).
- `hdPose3d_stage1_coco19` JSONs must contain `bodies` with Panoptic COCO19 keypoints in world coordinates.
- Only cameras `(panel=0,node=0)` and `(0,1)` are used per config.

## 3. Calibration File Requirements

Place `calibration_160906_ian2.json` inside `data/panoptic/160906_ian2/` with:

- Array `"cameras"`, each camera has:
  - `"name": "00_00"` / `"00_01"`
  - `"panel": 0`, `"node": 0` or `1`
  - `"resolution": [1920, 1080]` (or the true native resolution of your hdImgs)
  - `"K"`: 3×3 (fx, 0, cx; 0, fy, cy; 0,0,1)
  - `"distCoef"`: 5-term radtan `[k1,k2,p1,p2,k3]` (if only 4 known, pad `k3=0.0`)
  - `"R"`: world→camera rotation (Panoptic world coordinates)
  - `"t"`: world→camera translation in centimeters (dataset multiplies by 10 → mm)

Sanity check script:
```
python - <<'PY'
import json, numpy as np
f='data/panoptic/160906_ian2/calibration_160906_ian2.json'
c=json.load(open(f))
for cam in c['cameras']:
    R=np.array(cam['R']); t=np.array(cam['t']).reshape(3)
    assert R.shape==(3,3)
    assert len(cam['distCoef']) in (4,5)
    print(cam['name'],'fx=',cam['K'][0][0],'fy=',cam['K'][1][1],'t(cm)=',t)
print('OK')
PY
```

If you derived `00_01` extrinsics relative to `00_00` (Kalibr `T_cn_cnm1`), run `tools/merge.py` to compose into Panoptic world (already in repo).

## 4. Config Adjustments

`configs/panoptic/demo_config_test_1.py` already sets:
```
seq_list=['160906_ian2']
cam_list=[(0,0),(0,1)]
image_size=[960,512]      # network input (not necessarily raw image resolution)
heatmap_size=[240,128]
num_joints=17
```
Do not change `seq_list` or `cam_list` if using exactly two cameras.

If your raw images are 1920×1080 but network uses 960×512, the pipeline’s affine transform downsamples; keep `image_size` as-is.

## 5. Running the Demo

Command (from repo root):

```
python3 demo.py ./configs/panoptic/demo_config_test_1.py ./checkpoints/resnet_50_deconv.pth.tar --gpu-id 0
```

Outputs:
- Console debug prints.
- Visualization video: `./vis_2d_bboxes.avi`
- Optional metrics if evaluation enabled.

## 6. Verifying Camera Load

Add a temporary print after dataset build (optional):

```
python - <<'PY'
from mmcv import Config
from mmpose.datasets import build_dataset
cfg=Config.fromfile('./configs/panoptic/demo_config_test_1.py')
d=build_dataset(cfg.data.test, dict(test_mode=True))
print('[CHECK] Loaded cameras:')
print(d[0]['img_metas'].data['camera'][0][0]['Kfull'])
print(d[0]['img_metas'].data['camera'][0][1]['Kfull'])
PY
```

Ensure K matches your calibration.

## 7. Common Failure Points

- NaNs: usually wrong R/T direction (must be world→camera) or unit (t should be centimeters).
- Zero skeletons: 2D detection failing → placeholder keypoints; check heatmap thresholds.
- Misaligned overlay: mismatched intrinsics/distortion vs actual hdImgs; keep original Panoptic K/dist for those images.

## 8. Updating Calibration Safely

If only 4 distortion coeffs known:
- Pad k3=0.0 (neutral).
Do NOT invent k3=1.0.

Example patch for a 4-term camera:

```
"distCoef": [k1, k2, p1, p2, 0.0]
```

## 9. Repro Checklist

1. Dataset tree matches section 2.
2. Calibration JSON passes sanity script.
3. Command in section 5 executed.
4. `vis_2d_bboxes.avi` generated without NaNs.
5. 3D skeletons appear centered and move with person.

If mismatch persists, dump first sample extrinsics:
```
python3 demo.py ./configs/panoptic/demo_config_test_1.py checkpoints/tempo_panoptic.pth --gpu-id 0 --cfg-options debug_cam_dump=True
```
(Implement a flag if needed.)

## 10. Citation

```
@inproceedings{choudhury2023tempo,
  title={TEMPO: Efficient multi-view pose estimation, tracking, and forecasting},
  author={Choudhury, Rohan and Kitani, Kris M and Jeni, L{\'a}szl{\'o} A},
  booktitle={ICCV},
  pages={14750--14760},
  year={2023}
}
```

## 11. Support

Check:
- `calibration_160906_ian2.json` R/T orientation
- Distortion length (5 preferred)
- Intrinsics aligned to raw image resolution

After corrections, rerun the demo command.
