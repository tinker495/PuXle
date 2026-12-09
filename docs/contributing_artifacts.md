# Contributing World-Model Artifacts

PuXle decouples runtime inference from personal Hugging Face accounts by loading official presets from a declarative JSON manifest (`puxle/data/world_model/manifest.json`) and supporting explicit `hf://` URIs for user-hosted models and datasets.

## Local Training and Saving

Train a world-model checkpoint to an explicit writable `.safetensors` output path so the read-only `HF_HUB_CACHE` is never modified:

```bash
puxle world-model-train train \
  --model RUBIKSCUBE \
  --output runs/my_rubikscube.safetensors
```

When saving programmatically via `WorldModelPuzzle.save_model(metadata=None, *, output_path=...)`:

- Always save canonical `float32` training weights (`aqt_cfg=None`). Quantized serving parameters containing `aqt` collections are rejected.
- Pass an explicit writable `output_path` ending in `.safetensors` when the puzzle was initialized from a manifest key or `hf://` URI.

## Uploading and Sharing via `hf://`

1. Authenticate with Hugging Face Hub:

   ```bash
   hf auth login
   ```

2. Upload your `.safetensors` checkpoint (or `.npy` dataset directory) to your own Hugging Face repository:

   ```bash
   hf upload <your-handle>/my-world-models runs/my_rubikscube.safetensors rubikscube/model.safetensors
   ```

3. Record the resulting 40-character commit SHA and load the artifact directly without maintainer approval:

   ```python
   from puxle import WorldModelPuzzle

   puzzle = WorldModelPuzzle(
       architecture="rubikscube",
       path="hf://<your-handle>/my-world-models@<40-char-sha>/rubikscube/model.safetensors",
       data_name="rubikscube",
       aqt_cfg="int8",
   )
   ```

   For custom datasets, pass `data_path="hf://datasets/<your-handle>/my-world-model-datasets@<40-char-sha>/rubikscube"`.

## Registering Official Catalog Presets

To propose an official preset in `puxle/data/world_model/manifest.json`:

1. Upload the `.safetensors` model (and `.npy` dataset if applicable) and copy its 40-character hex commit `revision`.
2. Add the entries under `models`, `datasets`, and `presets` in `puxle/data/world_model/manifest.json` (no `.pkl` entries).
3. Verify packaging and manifest contracts offline:

   ```bash
   python .github/scripts/check_runtime_contracts.py --root . --offline
   ```

## Cache Management and Legacy `.pkl` Paths

- Remote checkpoints and datasets are stored directly in `HF_HUB_CACHE` (controlled by `HF_HUB_CACHE` or `HF_HOME`). Clean unused snapshots with `hf cache scan` and `hf cache delete`.
- Passing a bare filename such as `"rubikscube_v2.pkl"` to `WorldModelPuzzle(path=...)` resolves relative to the current working directory rather than `$PUXLE_HOME` and triggers a `DeprecationWarning`. Use a manifest key (`"rubikscube"`), `WorldModelPresets.*`, an explicit local path (`./model.safetensors`), or an `hf://` URI.
