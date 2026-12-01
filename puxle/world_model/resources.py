"""Remote artifact resolution, HF cache helpers, and safetensors checkpoint I/O."""

from __future__ import annotations

import importlib.resources
import json
import os
import re
import tempfile
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, NoReturn

import huggingface_hub
import huggingface_hub.constants
import jax
import jax.numpy as jnp
import numpy as np
import safetensors
from flax.core import unfreeze
from flax.traverse_util import empty_node, flatten_dict, unflatten_dict
from huggingface_hub.errors import (
    EntryNotFoundError,
    GatedRepoError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from safetensors import safe_open
from safetensors.flax import save_file

INFERENCE_DATASET_FILES: tuple[str, ...] = ("inits.npy", "targets.npy")
TRAIN_DATASET_FILES: tuple[str, ...] = (
    "transition/images.npy",
    "transition/next_images.npy",
    "transition/actions.npy",
    "transition/eval_traj_images.npy",
    "transition/eval_actions.npy",
)

CHECKPOINT_SCHEMA_VERSION = "1"
CHECKPOINT_PRODUCER = "puxle"
CHECKPOINT_FORMAT = "flax_safetensors"
MANIFEST_SCHEMA_VERSION = 1

_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_REPO_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_PRESET_ARG_KEYS = frozenset(
    {"architecture", "path", "data_name", "aqt_cfg", "reverse_data"}
)


@dataclass(frozen=True)
class ParsedHfUri:
    """Parsed components of an explicit ``hf://`` artifact or dataset URI."""

    repo_type: Literal["model", "dataset"]
    repo_id: str
    revision: str | None
    subpath: str


@dataclass(frozen=True)
class WorldModelArtifactEntry:
    """Pinned model checkpoint entry in ``puxle/data/world_model/manifest.json``."""

    repo_id: str
    filename: str
    revision: str


@dataclass(frozen=True)
class WorldModelDatasetEntry:
    """Pinned dataset entry in ``puxle/data/world_model/manifest.json``."""

    repo_id: str
    subpath: str
    revision: str
    has_train_split: bool


@dataclass(frozen=True)
class WorldModelManifest:
    """Validated declarative manifest for official world-model assets."""

    schema_version: int
    models: Mapping[str, WorldModelArtifactEntry]
    datasets: Mapping[str, WorldModelDatasetEntry]
    presets: Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True)
class ResolvedWorldModelRef:
    """Resolved local path and provenance metadata for a world-model checkpoint."""

    path: Path
    is_local: bool
    allow_legacy_pickle: bool
    provenance: dict[str, Any] | None


def get_puxle_home() -> Path:
    """Return the writable workspace root used for PuXle-generated artifacts."""
    if configured := os.environ.get("PUXLE_HOME"):
        return Path(configured).expanduser()
    if cache_root := os.environ.get("XDG_CACHE_HOME"):
        return Path(cache_root).expanduser() / "puxle"
    return Path.home() / ".cache" / "puxle"


def world_model_root() -> Path:
    """Return the writable root directory for world-model datasets and checkpoints."""
    return get_puxle_home() / "world_model"


def world_model_checkpoint_path(filename: str | os.PathLike[str]) -> Path:
    """Resolve a checkpoint filename inside ``world_model_root()`` unless absolute."""
    path = Path(filename).expanduser()
    if path.is_absolute():
        return path
    return world_model_root() / "model" / "params" / path.name


def world_model_data_path(name: str) -> Path:
    """Return the dataset directory for a named world-model environment."""
    return world_model_root() / "data" / name


def _hf_hub_cache_root() -> Path:
    # Resolve dynamically from env vars so runtime overrides and test monkeypatches apply immediately.
    if configured := os.environ.get("HF_HUB_CACHE"):
        return Path(configured).expanduser().resolve()
    if hf_home := os.environ.get("HF_HOME"):
        return (Path(hf_home).expanduser() / "hub").resolve()
    return Path(huggingface_hub.constants.HF_HUB_CACHE).expanduser().resolve()


def is_path_in_hf_cache(path: str | os.PathLike[str]) -> bool:
    """Return whether ``path`` resolves inside the read-only ``HF_HUB_CACHE``."""
    resolved = Path(path).expanduser().resolve()
    return resolved.is_relative_to(_hf_hub_cache_root())


def is_explicit_local_checkpoint_path(value: str) -> bool:
    """Syntactically classify whether a model reference denotes a local file path."""
    return (
        value.endswith((".safetensors", ".pkl"))
        or "/" in value
        or "\\" in value
        or value.startswith((".", "~"))
    )


def _validate_subpath(subpath: str, *, allow_empty: bool) -> str:
    if not subpath:
        if allow_empty:
            return ""
        raise ValueError("HF URI subpath must not be empty.")
    if subpath.startswith("/"):
        raise ValueError(f"HF URI subpath must not start with '/': {subpath!r}")
    if "\\" in subpath:
        raise ValueError(f"HF URI subpath must not contain backslashes: {subpath!r}")
    parts = subpath.split("/")
    for part in parts:
        if not part or part in (".", ".."):
            raise ValueError(
                f"HF URI subpath contains invalid path segment: {subpath!r}"
            )
    return subpath


def parse_hf_uri(
    uri: str, *, expected_repo_type: Literal["model", "dataset"]
) -> ParsedHfUri:
    """Parse ``hf://[datasets/]<owner>/<repo>[@<revision>][/<subpath>]`` without network calls."""
    if not isinstance(uri, str) or not uri.startswith("hf://"):
        raise ValueError(f"Expected an 'hf://' URI, got {uri!r}.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in uri):
        raise ValueError("HF URI must not contain control characters.")
    if "\\" in uri:
        raise ValueError(f"HF URI must not contain backslashes: {uri!r}")

    remainder = uri[len("hf://") :]
    if remainder.startswith("datasets/"):
        repo_type: Literal["model", "dataset"] = "dataset"
        remainder = remainder[len("datasets/") :]
    else:
        repo_type = "model"

    if repo_type != expected_repo_type:
        raise ValueError(
            f"Expected a '{expected_repo_type}' hf:// URI, got '{repo_type}': {uri!r}"
        )

    parts = remainder.split("/", 2)
    if len(parts) < 2:
        raise ValueError(f"HF URI must include '<owner>/<repo>': {uri!r}")
    owner, repo_and_rev = parts[0], parts[1]
    subpath_raw = parts[2] if len(parts) == 3 else ""

    if not owner or not _REPO_SEGMENT_RE.match(owner) or owner in (".", ".."):
        raise ValueError(f"Invalid HF owner in URI: {uri!r}")

    if "@" in repo_and_rev:
        repo, revision = repo_and_rev.split("@", 1)
        if not revision or any(ch in revision for ch in ("/", "\\", "@")):
            raise ValueError(f"Invalid HF revision in URI: {uri!r}")
    else:
        repo, revision = repo_and_rev, None

    if not repo or not _REPO_SEGMENT_RE.match(repo) or repo in (".", ".."):
        raise ValueError(f"Invalid HF repository name in URI: {uri!r}")

    subpath = _validate_subpath(
        subpath_raw, allow_empty=(expected_repo_type == "dataset")
    )
    if expected_repo_type == "model" and not subpath.endswith(".safetensors"):
        raise ValueError(
            f"Remote model URI must point to a '.safetensors' file, got: {uri!r}"
        )

    return ParsedHfUri(
        repo_type=repo_type,
        repo_id=f"{owner}/{repo}",
        revision=revision,
        subpath=subpath,
    )


def _validate_manifest_revision(revision: Any, context: str) -> str:
    if not isinstance(revision, str) or not _REVISION_RE.match(revision):
        raise ValueError(
            f"Manifest entry '{context}' must pin a 40-char lowercase hex revision, got {revision!r}."
        )
    return revision


@lru_cache(maxsize=1)
def load_world_model_manifest() -> WorldModelManifest:
    """Load and validate the packaged ``world_model/manifest.json`` catalog."""
    raw_text = (
        importlib.resources.files("puxle.data")
        .joinpath("world_model", "manifest.json")
        .read_text(encoding="utf-8")
    )
    payload = json.loads(raw_text)
    if not isinstance(payload, dict):
        raise ValueError("World-model manifest root must be a JSON object.")
    if payload.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported world-model manifest schema_version: {payload.get('schema_version')!r}"
        )

    raw_models = payload.get("models")
    raw_datasets = payload.get("datasets")
    raw_presets = payload.get("presets")
    if (
        not isinstance(raw_models, dict)
        or not isinstance(raw_datasets, dict)
        or not isinstance(raw_presets, dict)
    ):
        raise ValueError(
            "World-model manifest must define object maps for 'models', 'datasets', and 'presets'."
        )

    models: dict[str, WorldModelArtifactEntry] = {}
    for key, entry in raw_models.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest model '{key}' must be an object.")
        repo_id = entry.get("repo_id")
        filename = entry.get("filename")
        revision = _validate_manifest_revision(entry.get("revision"), f"models.{key}")
        if not isinstance(repo_id, str) or "/" not in repo_id:
            raise ValueError(f"Manifest model '{key}' has invalid repo_id: {repo_id!r}")
        if not isinstance(filename, str) or not filename.endswith(".safetensors"):
            raise ValueError(
                f"Manifest model '{key}' must reference a '.safetensors' file, got {filename!r}."
            )
        _validate_subpath(filename, allow_empty=False)
        models[key] = WorldModelArtifactEntry(
            repo_id=repo_id, filename=filename, revision=revision
        )

    datasets: dict[str, WorldModelDatasetEntry] = {}
    for key, entry in raw_datasets.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest dataset '{key}' must be an object.")
        repo_id = entry.get("repo_id")
        subpath = entry.get("subpath")
        revision = _validate_manifest_revision(entry.get("revision"), f"datasets.{key}")
        has_train_split = entry.get("has_train_split")
        if not isinstance(repo_id, str) or "/" not in repo_id:
            raise ValueError(
                f"Manifest dataset '{key}' has invalid repo_id: {repo_id!r}"
            )
        if not isinstance(subpath, str):
            raise ValueError(
                f"Manifest dataset '{key}' subpath must be a string, got {subpath!r}"
            )
        _validate_subpath(subpath, allow_empty=True)
        if not isinstance(has_train_split, bool):
            raise ValueError(
                f"Manifest dataset '{key}' must define boolean 'has_train_split'."
            )
        datasets[key] = WorldModelDatasetEntry(
            repo_id=repo_id,
            subpath=subpath,
            revision=revision,
            has_train_split=has_train_split,
        )

    presets: dict[str, Mapping[str, Any]] = {}
    for name, cfg in raw_presets.items():
        if not isinstance(cfg, dict):
            raise ValueError(f"Manifest preset '{name}' must be an object.")
        extra_keys = set(cfg) - _PRESET_ARG_KEYS
        if extra_keys:
            raise ValueError(
                f"Manifest preset '{name}' contains unsupported keys: {sorted(extra_keys)}"
            )
        model_key = cfg.get("path")
        data_key = cfg.get("data_name")
        if not isinstance(model_key, str) or model_key not in models:
            raise ValueError(
                f"Manifest preset '{name}' references unknown model key {model_key!r}."
            )
        if not isinstance(data_key, str) or data_key not in datasets:
            raise ValueError(
                f"Manifest preset '{name}' references unknown dataset key {data_key!r}."
            )
        presets[name] = MappingProxyType(dict(cfg))

    return WorldModelManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        models=MappingProxyType(models),
        datasets=MappingProxyType(datasets),
        presets=MappingProxyType(presets),
    )


def _extract_resolved_revision(
    downloaded_path: Path, requested_revision: str | None
) -> str | None:
    if requested_revision is not None and _REVISION_RE.match(requested_revision):
        return requested_revision
    parts = downloaded_path.parts
    for idx, part in enumerate(parts[:-1]):
        if part == "snapshots" and _REVISION_RE.match(parts[idx + 1]):
            return parts[idx + 1]
    return None


def _raise_mapped_hf_error(
    exc: Exception, *, uri: str, revision: str | None
) -> NoReturn:
    if isinstance(exc, GatedRepoError):
        raise PermissionError(
            f"Access denied for gated Hugging Face resource '{uri}'. "
            "Authenticate with `hf auth login` or set `HF_TOKEN`."
        ) from exc
    if isinstance(
        exc,
        (
            RepositoryNotFoundError,
            RevisionNotFoundError,
            EntryNotFoundError,
            LocalEntryNotFoundError,
        ),
    ):
        rev_note = f" (revision={revision})" if revision else ""
        offline_note = (
            " HF_HUB_OFFLINE=1 is active; unset it or warm the cache online first."
            if os.environ.get("HF_HUB_OFFLINE")
            else ""
        )
        raise FileNotFoundError(
            f"Hugging Face resource not found: '{uri}'{rev_note}.{offline_note}"
        ) from exc
    raise exc


def _warn_if_unpinned_revision(
    uri: str, requested_revision: str | None, resolved_revision: str | None
) -> None:
    if requested_revision is None or not _REVISION_RE.match(requested_revision):
        pinned_hint = (
            f" Pin '@{resolved_revision}' for reproducibility."
            if resolved_revision is not None
            else " Pin a 40-char '@<revision>' SHA for reproducibility."
        )
        warnings.warn(
            f"Loaded unpinned Hugging Face resource '{uri}' "
            f"(resolved_revision={resolved_revision!r}).{pinned_hint}",
            UserWarning,
            stacklevel=3,
        )


def resolve_world_model_checkpoint(
    ref: str | os.PathLike[str],
) -> ResolvedWorldModelRef:
    """Resolve a checkpoint reference (``hf://`` URI, local path, or manifest alias)."""
    ref_str = os.fspath(ref)
    if ref_str.startswith("hf://"):
        parsed = parse_hf_uri(ref_str, expected_repo_type="model")
        try:
            cached = huggingface_hub.hf_hub_download(
                repo_id=parsed.repo_id,
                repo_type="model",
                filename=parsed.subpath,
                revision=parsed.revision,
            )
        except (
            RepositoryNotFoundError,
            RevisionNotFoundError,
            EntryNotFoundError,
            LocalEntryNotFoundError,
            GatedRepoError,
        ) as exc:
            _raise_mapped_hf_error(exc, uri=ref_str, revision=parsed.revision)
        resolved_path = Path(cached)
        resolved_rev = _extract_resolved_revision(resolved_path, parsed.revision)
        _warn_if_unpinned_revision(ref_str, parsed.revision, resolved_rev)
        return ResolvedWorldModelRef(
            path=resolved_path,
            is_local=False,
            allow_legacy_pickle=False,
            provenance={
                "artifact_uri": ref_str,
                "repo_id": parsed.repo_id,
                "subpath": parsed.subpath,
                "requested_revision": parsed.revision,
                "resolved_revision": resolved_rev,
                "artifact_format": "safetensors",
            },
        )

    if is_explicit_local_checkpoint_path(ref_str):
        local_path = Path(ref_str).expanduser()
        if not local_path.is_file():
            raise FileNotFoundError(
                f"World-model checkpoint file not found: '{local_path}'"
            )
        is_pkl = local_path.suffix == ".pkl"
        return ResolvedWorldModelRef(
            path=local_path,
            is_local=True,
            allow_legacy_pickle=is_pkl,
            provenance=None,
        )

    manifest = load_world_model_manifest()
    entry = manifest.models.get(ref_str)
    if entry is None:
        available = sorted(manifest.models)
        raise ValueError(
            f"Unknown world-model checkpoint key '{ref_str}'. "
            f"Available manifest keys: {available}. "
            "Pass a local '.safetensors' path or an 'hf://owner/repo/file.safetensors' URI."
        )
    uri = f"hf://{entry.repo_id}@{entry.revision}/{entry.filename}"
    try:
        cached = huggingface_hub.hf_hub_download(
            repo_id=entry.repo_id,
            repo_type="model",
            filename=entry.filename,
            revision=entry.revision,
        )
    except (
        RepositoryNotFoundError,
        RevisionNotFoundError,
        EntryNotFoundError,
        LocalEntryNotFoundError,
        GatedRepoError,
    ) as exc:
        _raise_mapped_hf_error(exc, uri=uri, revision=entry.revision)
    resolved_path = Path(cached)
    resolved_rev = _extract_resolved_revision(resolved_path, entry.revision)
    return ResolvedWorldModelRef(
        path=resolved_path,
        is_local=False,
        allow_legacy_pickle=False,
        provenance={
            "artifact_uri": uri,
            "repo_id": entry.repo_id,
            "subpath": entry.filename,
            "requested_revision": entry.revision,
            "resolved_revision": resolved_rev,
            "artifact_format": "safetensors",
        },
    )


def download_world_model_dataset(
    data_name_or_uri: str,
    *,
    split: Literal["inference", "train"] = "inference",
) -> Path:
    """Download selected files of a world-model dataset into ``HF_HUB_CACHE``."""
    if split not in ("inference", "train"):
        raise ValueError(f"Unsupported dataset split: {split!r}")

    if data_name_or_uri.startswith("hf://"):
        parsed = parse_hf_uri(data_name_or_uri, expected_repo_type="dataset")
        repo_id = parsed.repo_id
        subpath = parsed.subpath
        revision: str | None = parsed.revision
        uri = data_name_or_uri
    else:
        manifest = load_world_model_manifest()
        entry = manifest.datasets.get(data_name_or_uri)
        if entry is None:
            available = sorted(manifest.datasets)
            raise ValueError(
                f"Unknown world-model dataset '{data_name_or_uri}'. "
                f"Available manifest datasets: {available}."
            )
        if split == "train" and not entry.has_train_split:
            raise ValueError(
                f"Dataset '{data_name_or_uri}' does not provide a training split."
            )
        repo_id = entry.repo_id
        subpath = entry.subpath
        revision = entry.revision
        uri = (
            f"hf://datasets/{repo_id}@{revision}/{subpath}"
            if subpath
            else f"hf://datasets/{repo_id}@{revision}"
        )

    files = (
        INFERENCE_DATASET_FILES
        if split == "inference"
        else (*INFERENCE_DATASET_FILES, *TRAIN_DATASET_FILES)
    )
    allow_patterns = [f"{subpath}/{rel}" if subpath else rel for rel in files]

    try:
        snapshot_dir = huggingface_hub.snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            allow_patterns=allow_patterns,
        )
    except (
        RepositoryNotFoundError,
        RevisionNotFoundError,
        EntryNotFoundError,
        LocalEntryNotFoundError,
        GatedRepoError,
    ) as exc:
        _raise_mapped_hf_error(exc, uri=uri, revision=revision)

    snapshot_path = Path(snapshot_dir)
    if data_name_or_uri.startswith("hf://"):
        resolved_rev = _extract_resolved_revision(snapshot_path, revision)
        _warn_if_unpinned_revision(uri, revision, resolved_rev)

    return snapshot_path / subpath if subpath else snapshot_path


def _validate_tree_keys_no_slash(tree: Any, prefix: str = "") -> None:
    if not isinstance(tree, Mapping):
        return
    for key, value in tree.items():
        if not isinstance(key, str):
            raise ValueError(
                f"Checkpoint parameter keys must be strings, got {type(key).__name__} at '{prefix}'."
            )
        if "/" in key:
            raise ValueError(
                f"Checkpoint parameter key {key!r} at '{prefix}' must not contain '/'."
            )
        next_prefix = f"{prefix}/{key}" if prefix else key
        _validate_tree_keys_no_slash(value, next_prefix)


def save_world_model_checkpoint(
    path: str | os.PathLike[str],
    params: Any,
    metadata: Mapping[str, Any],
) -> Path:
    """Atomically serialize Flax world-model parameters and metadata to ``.safetensors``."""
    target = Path(path).expanduser()
    if target.suffix != ".safetensors":
        raise ValueError(
            f"World-model checkpoints must be saved with '.safetensors' suffix, got '{target}'."
        )
    if is_path_in_hf_cache(target):
        raise ValueError(
            f"Refusing to write checkpoint inside read-only HF_HUB_CACHE: '{target}'."
        )

    unfrozen = unfreeze(params)
    if not isinstance(unfrozen, Mapping) or not unfrozen:
        raise ValueError(
            "World-model parameters must be a non-empty mapping before saving."
        )
    if "aqt" in unfrozen:
        raise ValueError(
            "Refusing to save serving parameters containing the 'aqt' collection; "
            "save canonical float32 training parameters (aqt_cfg=None)."
        )
    _validate_tree_keys_no_slash(unfrozen)

    flat = flatten_dict(dict(unfrozen), sep="/", keep_empty_nodes=True)
    empty_collections = sorted(k for k, v in flat.items() if v is empty_node)
    tensors: dict[str, Any] = {}
    for key, value in flat.items():
        if value is empty_node:
            continue
        if not isinstance(value, (jax.Array, np.ndarray)):
            raise ValueError(
                f"Checkpoint leaf '{key}' is not a tensor/array: {type(value).__name__}."
            )
        if jnp.issubdtype(value.dtype, jnp.floating) and not bool(
            jnp.all(jnp.isfinite(value))
        ):
            raise ValueError(f"Checkpoint tensor '{key}' contains NaN or Inf values.")
        tensors[key] = value

    if not tensors:
        raise ValueError("Refusing to save checkpoint with zero tensor leaves.")

    metadata_payload = dict(metadata)
    metadata_payload["empty_collections"] = empty_collections
    metadata_payload["timestamp"] = datetime.now().isoformat()
    header = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "producer": CHECKPOINT_PRODUCER,
        "format": CHECKPOINT_FORMAT,
        "metadata_json": json.dumps(metadata_payload, allow_nan=False),
    }

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_file(tensors, tmp_path, metadata=header)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def _load_legacy_pickle(path: Path) -> tuple[Any, dict[str, Any]]:
    import pickle  # Lazy import so remote/safetensors paths never import pickle.

    try:
        with open(path, "rb") as file:
            loaded = pickle.load(file)
    except (
        FileNotFoundError,
        pickle.PickleError,
        EOFError,
        OSError,
        ValueError,
    ) as exc:
        raise ValueError(
            f"Failed to load legacy pickle checkpoint '{path}': {exc}"
        ) from exc

    if isinstance(loaded, dict) and "metadata" in loaded:
        params = loaded.get("params")
        meta = loaded.get("metadata") or {}
        if params is None or not isinstance(meta, dict):
            raise ValueError(f"Invalid legacy pickle checkpoint payload in '{path}'.")
        return params, dict(meta)
    if isinstance(loaded, dict) and loaded:
        return loaded, {}
    raise ValueError(f"Unrecognized legacy pickle checkpoint format in '{path}'.")


def load_world_model_checkpoint(
    path: str | os.PathLike[str],
    *,
    allow_legacy_pickle: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Load a ``.safetensors`` (or quarantined local ``.pkl``) world-model checkpoint."""
    source = Path(path)
    if source.suffix == ".pkl":
        if not allow_legacy_pickle:
            raise ValueError(
                f"Refusing to load '.pkl' checkpoint '{source}' without explicit local legacy mode."
            )
        warnings.warn(
            f"Loading legacy local '.pkl' checkpoint '{source}' is deprecated and will be "
            "removed in a follow-up release; re-save it as '.safetensors'.",
            DeprecationWarning,
            stacklevel=2,
        )
        return _load_legacy_pickle(source)

    try:
        with safe_open(source, framework="flax") as handle:
            header = handle.metadata() or {}
            if header.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported checkpoint schema_version in '{source}': "
                    f"{header.get('schema_version')!r}"
                )
            if header.get("producer") != CHECKPOINT_PRODUCER:
                raise ValueError(
                    f"Unexpected checkpoint producer in '{source}': {header.get('producer')!r}"
                )
            if header.get("format") != CHECKPOINT_FORMAT:
                raise ValueError(
                    f"Unsupported checkpoint format in '{source}': {header.get('format')!r}"
                )
            raw_meta = header.get("metadata_json")
            if not raw_meta:
                raise ValueError(f"Checkpoint '{source}' is missing 'metadata_json'.")
            parsed_meta = json.loads(raw_meta)
            if not isinstance(parsed_meta, dict):
                raise ValueError(
                    f"Checkpoint '{source}' metadata_json must decode to an object."
                )

            keys = list(handle.keys())
            if not keys:
                raise ValueError(f"Checkpoint '{source}' contains no tensors.")
            tensors: dict[str, Any] = {key: handle.get_tensor(key) for key in keys}
    except safetensors.SafetensorError as exc:
        raise ValueError(
            f"Corrupt or unreadable safetensors checkpoint '{source}': {exc}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON metadata in safetensors checkpoint '{source}': {exc}"
        ) from exc

    empty_collections = parsed_meta.pop("empty_collections", [])
    if not isinstance(empty_collections, list) or not all(
        isinstance(item, str) for item in empty_collections
    ):
        raise ValueError(f"Invalid 'empty_collections' metadata in '{source}'.")
    parsed_meta.pop("timestamp", None)

    for empty_key in empty_collections:
        tensors[empty_key] = empty_node

    params = unflatten_dict(tensors, sep="/")
    return params, parsed_meta


__all__ = [
    "INFERENCE_DATASET_FILES",
    "TRAIN_DATASET_FILES",
    "ParsedHfUri",
    "ResolvedWorldModelRef",
    "WorldModelArtifactEntry",
    "WorldModelDatasetEntry",
    "WorldModelManifest",
    "download_world_model_dataset",
    "get_puxle_home",
    "is_explicit_local_checkpoint_path",
    "is_path_in_hf_cache",
    "load_world_model_checkpoint",
    "load_world_model_manifest",
    "parse_hf_uri",
    "resolve_world_model_checkpoint",
    "save_world_model_checkpoint",
    "world_model_checkpoint_path",
    "world_model_data_path",
    "world_model_root",
]
