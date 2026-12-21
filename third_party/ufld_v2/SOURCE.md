# Vendored UFLD-v2 (Inference Only)

- **Upstream repository:** https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2
- **Commit hash:** `c903880678454dfd9b55a63022368db05c00bc6d`
- **License:** MIT (`LICENSE` copied verbatim)
- **Purpose:** Inference-only extraction for CULane ResNet-18 lane detection in SOVA M2.
- **Excluded (not vendored, not installed):** `INSTALL.md` training dependencies (Python 3.7, NVIDIA DALI, `my_interp/build.sh`), `train.py`, `test.py`, `data/`, `evaluation/`, `utils/` (`addict`, `pathspec`, `mmcv`), and TensorRT scripts.

## Files copied
- `LICENSE` — unmodified copy from upstream root.
- `configs/culane_res18.py` — unmodified copy from upstream `configs/culane_res18.py`.
- `demo.py` — unmodified copy from upstream `demo.py` (kept as reference for preprocessing normalization and `pred2coords` post-processing).
- `model/backbone.py` — copied from upstream `model/backbone.py` with minimal edits (see below).
- `model/model_culane.py` — copied from upstream `model/model_culane.py` with minimal edits (see below).
- `__init__.py`, `model/__init__.py` — empty package markers added for isolated Python imports.

## Modifications made
### `model/backbone.py`
1. Removed unused `pdb` import.
2. Replaced deprecated `pretrained=pretrained` argument on `torchvision.models.*` constructors with `weights="DEFAULT" if pretrained else None` so `torchvision 0.29.x` runs without deprecation warnings and never downloads ImageNet weights when `pretrained=False`.
3. Reformatted whitespace to standard LF line endings.

### `model/model_culane.py`
1. Changed `from model.backbone import resnet` to relative import `from .backbone import resnet` to avoid colliding with any top-level `model` package.
2. Removed unused `numpy`, `model.layer.CoordConv`, and `model.seg_model.SegHead` imports.
3. Inlined `initialize_weights` / `real_init_weights` (from upstream `utils/common.py`) as `_initialize_weights` / `_real_init_weights` so inference does not import `data.dali_data`, `pathspec`, or `utils.dist_utils`.
4. Replaced `self.seg_head = SegHead(...)` under `if self.use_aux:` with `raise NotImplementedError(...)` (CULane ResNet-18 sets `use_aux=False`).
5. Changed `parsingNet.__init__` default `pretrained=True` to `pretrained=False` and updated `get_model(cfg, device='cpu', pretrained=False)` to move the model to `device` instead of unconditionally calling `.cuda()` and downloading ImageNet weights.
6. Reformatted whitespace to standard LF line endings.
