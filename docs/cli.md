# Command-line interface

PuXle owns the puzzle-only command-line workflows. Run them through the installed
`puxle` command or from a checkout with `python main.py`.

## Human play

```bash
puxle human-play --puzzle SlidePuzzle --puzzle-args '{"size": 4}' --seed 0
```

Choose actions with their displayed number or `WASD`; enter `q` to exit.

## World-model datasets

```bash
puxle world-model-train make-transition-dataset --puzzle RubiksCube
puxle world-model-train make-sample-data --puzzle RubiksCube
puxle world-model-train make-eval-trajectory --puzzle RubiksCube
```

By default, generated datasets and locally trained checkpoints are stored below
`$PUXLE_HOME/world_model`. If `PUXLE_HOME` is unset, PuXle uses
`$XDG_CACHE_HOME/puxle` or `~/.cache/puxle`. Remote official checkpoints and
datasets are cached in the shared Hugging Face Hub cache (`HF_HUB_CACHE`).

Use `--output-dir` to override a dataset command's destination.

## World-model training

```bash
puxle world-model-train train \
  --model RUBIKSCUBE \
  --output runs/rubikscube.safetensors \
  --reset
```

- `--output` writes checkpoints atomically as `.safetensors` to an explicit
  local path (defaulting to `$PUXLE_HOME/world_model/model/params/<model>.safetensors`).
- `--data-dir` reads a local `transition/` directory produced by
  `make-transition-dataset` and `make-eval-trajectory`; when omitted, `train`
  downloads the manifest dataset's training split into `HF_HUB_CACHE`.

Available model names are the preset keys exposed by
`puxle.WorldModelPresets.all()`.
