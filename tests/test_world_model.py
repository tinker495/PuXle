import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax.traverse_util import flatten_dict


def test_world_model_public_api_exposes_adapter_and_presets():
    """Author: tinker495.

    Why: Verifies that ``WorldModelPuzzle`` and ``WorldModelPresets`` are exposed
    from top-level ``puxle``, ``puxle.puzzles.adapters``, and
    ``puxle.puzzles.adapters.world_model``, matching ``CayleyPuzzle``/``PDDL``.
    """
    from puxle import WorldModelPresets, WorldModelPuzzle
    from puxle.puzzles import (
        WorldModelPresets as PuzzlesWorldModelPresets,
    )
    from puxle.puzzles import (
        WorldModelPuzzle as PuzzlesWorldModelPuzzle,
    )
    from puxle.puzzles.adapters import (
        WorldModelPresets as AdaptersWorldModelPresets,
    )
    from puxle.puzzles.adapters import (
        WorldModelPuzzle as AdaptersWorldModelPuzzle,
    )
    from puxle.puzzles.adapters.world_model import (
        WorldModelPresets as DirectWorldModelPresets,
    )
    from puxle.puzzles.adapters.world_model import (
        WorldModelPuzzle as DirectWorldModelPuzzle,
    )

    assert WorldModelPuzzle is PuzzlesWorldModelPuzzle
    assert WorldModelPuzzle is AdaptersWorldModelPuzzle
    assert WorldModelPuzzle is DirectWorldModelPuzzle
    assert WorldModelPresets is PuzzlesWorldModelPresets
    assert WorldModelPresets is AdaptersWorldModelPresets
    assert WorldModelPresets is DirectWorldModelPresets
    assert WorldModelPuzzle.list_sources() == {
        "architectures": [
            "rubikscube",
            "rubikscube_optimized",
            "sokoban",
            "sokoban_optimized",
        ],
        "presets": sorted(WorldModelPresets.all()),
    }


def test_world_model_target_is_not_fixed():
    from puxle import WorldModelPuzzle

    assert object.__new__(WorldModelPuzzle).fixed_target is False


def test_world_model_presets_own_architecture_and_checkpoint_pairs():
    """Author: tinker495.

    Why: Locks the canonical ``WorldModelPresets`` registry backed by
    ``puxle/data/world_model/manifest.json`` without hardcoded ``.pkl`` paths.
    """
    from puxle import WorldModelPresets

    presets = WorldModelPresets.all()
    assert {name: dict(cfg) for name, cfg in presets.items()} == {
        "RUBIKSCUBE": {
            "architecture": "rubikscube",
            "data_name": "rubikscube",
            "path": "rubikscube",
            "aqt_cfg": "int8",
            "reverse_data": False,
        },
        "RUBIKSCUBE_TEST": {
            "architecture": "rubikscube",
            "data_name": "rubikscube_test",
            "path": "rubikscube",
            "aqt_cfg": "int8",
            "reverse_data": False,
        },
        "RUBIKSCUBE_REVERSED": {
            "architecture": "rubikscube",
            "data_name": "rubikscube",
            "reverse_data": True,
            "path": "rubikscube",
            "aqt_cfg": "int8",
        },
        "RUBIKSCUBE_OPTIMIZED": {
            "architecture": "rubikscube_optimized",
            "data_name": "rubikscube",
            "path": "rubikscube_optimized",
            "aqt_cfg": "int8",
            "reverse_data": False,
        },
        "RUBIKSCUBE_OPTIMIZED_TEST": {
            "architecture": "rubikscube_optimized",
            "data_name": "rubikscube_test",
            "path": "rubikscube_optimized",
            "aqt_cfg": "int8",
            "reverse_data": False,
        },
        "RUBIKSCUBE_OPTIMIZED_REVERSED": {
            "architecture": "rubikscube_optimized",
            "data_name": "rubikscube",
            "reverse_data": True,
            "path": "rubikscube_optimized",
            "aqt_cfg": "int8",
        },
        "SOKOBAN": {
            "architecture": "sokoban",
            "data_name": "sokoban",
            "path": "sokoban",
            "aqt_cfg": "int8",
            "reverse_data": False,
        },
        "SOKOBAN_OPTIMIZED": {
            "architecture": "sokoban_optimized",
            "data_name": "sokoban",
            "path": "sokoban_optimized",
            "aqt_cfg": "int8",
            "reverse_data": False,
        },
    }


def test_world_model_preset_resolves_manifest_key_and_hf_cache(monkeypatch, tmp_path):
    """Author: tinker495.

    Why: Ensures preset checkpoint keys resolve through the manifest into
    ``HF_HUB_CACHE`` instead of copying into ``$PUXLE_HOME``.
    """
    from puxle import WorldModelPresets, WorldModelPuzzle
    from puxle.world_model import (
        load_world_model_manifest,
        resolve_world_model_checkpoint,
    )

    monkeypatch.setenv("PUXLE_HOME", str(tmp_path / "puxle_home"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf_cache"))
    monkeypatch.setattr(WorldModelPuzzle, "data_init", lambda self: None)

    serving_puzzle = WorldModelPuzzle(**WorldModelPresets.SOKOBAN, init_params=True)
    assert serving_puzzle.path == "sokoban"
    assert serving_puzzle.aqt_cfg == "int8"

    training_puzzle = WorldModelPuzzle(
        **(dict(WorldModelPresets.SOKOBAN) | {"init_params": True, "aqt_cfg": None})
    )
    assert training_puzzle.path == "sokoban"
    assert training_puzzle.aqt_cfg is None

    manifest = load_world_model_manifest()
    expected_entry = manifest.models["sokoban"]
    fake_cached = (
        tmp_path
        / "hf_cache"
        / "models--org--repo"
        / "snapshots"
        / expected_entry.revision
        / "model.safetensors"
    )
    fake_cached.parent.mkdir(parents=True, exist_ok=True)
    fake_cached.write_bytes(b"stub")

    calls = []

    def fake_download(*, repo_id, repo_type, filename, revision):
        calls.append((repo_id, repo_type, filename, revision))
        return str(fake_cached)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    resolved = resolve_world_model_checkpoint("sokoban")
    assert calls == [
        (
            expected_entry.repo_id,
            "model",
            expected_entry.filename,
            expected_entry.revision,
        )
    ]
    assert resolved.path == fake_cached
    assert resolved.allow_legacy_pickle is False
    assert resolved.provenance is not None
    assert resolved.provenance["resolved_revision"] == expected_entry.revision


def test_world_model_checkpoint_round_trip_preserves_flax_tree(tmp_path):
    """Author: tinker495.

    Why: Verifies ``.safetensors`` round-trip preserves the Flax parameter tree
    and backward-compatible positional ``metadata`` argument under ``extra``.
    """
    from puxle import WorldModelPuzzle

    class TinyWorldModel(WorldModelPuzzle):
        def data_init(self):
            self.inits = jnp.zeros((1, 2), dtype=jnp.uint8)
            self.targets = self.inits
            self.init_state_size = 1

    path = str(tmp_path / "world_model.safetensors")
    model = TinyWorldModel(
        data_path="unused",
        data_shape=(2,),
        latent_shape=(8,),
        action_size=2,
        init_params=True,
        path=path,
    )
    keys = flatten_dict(model.params)
    assert ("params", "autoencoder", "encoder", "Dense_0", "kernel") in keys
    assert ("params", "world_model", "Dense_3", "kernel") in keys

    model.save_model({"test": True})
    loaded = TinyWorldModel(
        data_path="unused",
        data_shape=(2,),
        latent_shape=(8,),
        action_size=2,
        path=path,
    )

    assert loaded.metadata["extra"]["test"] is True
    for actual, expected in zip(
        jax.tree_util.tree_leaves(loaded.params),
        jax.tree_util.tree_leaves(model.params),
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)


def test_world_model_int8_serving_freezes_quantized_weights():
    from aqt.jax.v2.flax import aqt_flax

    from puxle import WorldModelPuzzle

    class TinyWorldModel(WorldModelPuzzle):
        def data_init(self):
            self.inits = jnp.zeros((1, 2), dtype=jnp.uint8)
            self.targets = self.inits
            self.init_state_size = 1

    model = TinyWorldModel(
        data_path="unused",
        data_shape=(2,),
        latent_shape=(8,),
        action_size=2,
        init_params=True,
        aqt_cfg="int8",
    )

    assert model.model.autoencoder.quant_mode is aqt_flax.QuantMode.SERVE
    assert any(
        leaf.dtype == jnp.int8
        for leaf in jax.tree_util.tree_leaves(model.params["aqt"])
        if hasattr(leaf, "dtype")
    )
    encoded = model.model.apply(
        model.params,
        jnp.zeros((1, 2)),
        method=model.model.encode,
    )
    assert encoded.shape == (1, 8)


def test_world_model_filled_false_preserves_state_and_returns_float32_costs():
    """Author: tinker495.

    Why: Regression test enforcing Puzzle's ``filled=False`` state-preservation
    contract and ``float32`` cost dtype on ``WorldModelPuzzle``.
    """
    from puxle import WorldModelPuzzle

    class TinyWorldModel(WorldModelPuzzle):
        def data_init(self):
            self.inits = jnp.zeros((1, 2), dtype=jnp.uint8)
            self.targets = self.inits
            self.init_state_size = 1

    model = TinyWorldModel(
        data_path="unused",
        data_shape=(2,),
        latent_shape=(8,),
        action_size=2,
        init_params=True,
    )
    solve_config, state = model.get_inits(jax.random.PRNGKey(0))

    blocked_states, blocked_costs = model.get_neighbours(
        solve_config, state, filled=False
    )
    assert blocked_costs.dtype == jnp.float32
    assert jnp.all(jnp.isinf(blocked_costs))
    for i in range(model.action_size):
        assert blocked_states[i] == state

    _, active_costs = model.get_neighbours(solve_config, state, filled=True)
    assert active_costs.dtype == jnp.float32
    assert jnp.all(active_costs == 1.0)


def test_world_model_inverse_neighbours_contract_and_action_strings(monkeypatch):
    """Author: tinker495.

    Why: Ensures reversible world models permute inverse neighbours according to
    ``inverse_action_map``, non-reversible ones raise ``NotImplementedError``,
    and architecture presets expose meaningful ``action_to_string`` labels.
    """
    from puxle import WorldModelPresets, WorldModelPuzzle

    monkeypatch.setattr(WorldModelPuzzle, "data_init", lambda self: None)

    rubik = WorldModelPuzzle(
        **(dict(WorldModelPresets.RUBIKSCUBE) | {"init_params": True, "aqt_cfg": None})
    )
    assert rubik.is_reversible is True
    assert rubik.action_to_string(0) == "L'"
    assert rubik.action_to_string(1) == "L"
    state = rubik.State.from_unpacked(
        latent=jnp.zeros(rubik.latent_shape, dtype=jnp.bool_)
    )
    sc = rubik.SolveConfig(
        InstanceContext=rubik.InstanceContext(),
        GoalSpec=state,
    )
    fwd_states, fwd_costs = rubik.get_neighbours(sc, state, filled=True)
    inv_states, inv_costs = rubik.get_inverse_neighbours(sc, state, filled=True)
    perm = rubik.inverse_action_map
    assert perm is not None
    assert jnp.array_equal(inv_costs, fwd_costs[perm])
    assert jnp.array_equal(inv_states.latent, fwd_states.latent[perm])

    sokoban = WorldModelPuzzle(
        **(dict(WorldModelPresets.SOKOBAN) | {"init_params": True, "aqt_cfg": None})
    )
    assert sokoban.is_reversible is False
    assert sokoban.action_to_string(0) == "←"
    soko_state = sokoban.State.from_unpacked(
        latent=jnp.zeros(sokoban.latent_shape, dtype=jnp.bool_)
    )
    soko_sc = sokoban.SolveConfig(
        InstanceContext=sokoban.InstanceContext(),
        GoalSpec=soko_state,
    )
    with pytest.raises(NotImplementedError):
        sokoban.get_inverse_neighbours(soko_sc, soko_state, filled=True)


def test_world_model_data_init_uses_custom_path_and_reverse_data(monkeypatch, tmp_path):
    """Author: tinker495.

    Why: Verifies ``data_init`` honors explicit ``data_path`` without triggering
    global Hugging Face downloads and swaps ``inits``/``targets`` when
    ``reverse_data=True``.
    """
    from puxle import WorldModelPuzzle

    data_dir = tmp_path / "custom_data"
    data_dir.mkdir()
    inits = np.ones((2, 4), dtype=np.uint8)
    targets = np.full((2, 4), 2, dtype=np.uint8)
    np.save(data_dir / "inits.npy", inits)
    np.save(data_dir / "targets.npy", targets)

    monkeypatch.setattr(
        "puxle.puzzles.adapters.world_model.world_model.download_world_model_dataset",
        lambda *args, **kwargs: pytest.fail(
            "download_world_model_dataset must not be called"
        ),
    )
    puzzle = WorldModelPuzzle(
        data_path=data_dir,
        data_shape=(4,),
        latent_shape=(8,),
        action_size=2,
        init_params=True,
        reverse_data=True,
    )
    assert np.array_equal(np.asarray(puzzle.inits), targets)
    assert np.array_equal(np.asarray(puzzle.targets), inits)
    assert puzzle.init_state_size == 2

    missing_dir = tmp_path / "missing_data"
    with pytest.raises(FileNotFoundError, match="custom data_path"):
        WorldModelPuzzle(
            data_path=missing_dir,
            data_shape=(4,),
            latent_shape=(8,),
            action_size=2,
            init_params=True,
        )


def test_world_model_train_builder_updates_params():
    from puxle.world_model import round_through_gradient, world_model_train_builder

    optimizer = optax.sgd(0.1)
    params = {"params": {"weight": jnp.array(0.0)}}

    def train_info_fn(params, data, next_data, action, training):
        del action, training
        weight = params["params"]["weight"]
        logits = jnp.broadcast_to(weight, (data.shape[0], 2))
        next_logits = jnp.broadcast_to(weight, (next_data.shape[0], 2))
        rounded = round_through_gradient(jax.nn.sigmoid(logits))
        rounded_next = round_through_gradient(jax.nn.sigmoid(next_logits))
        decoded = jnp.broadcast_to(weight, data.shape)
        next_decoded = jnp.broadcast_to(weight, next_data.shape)
        return (
            logits,
            rounded,
            decoded,
            next_logits,
            rounded_next,
            next_decoded,
            next_logits,
            rounded_next,
        ), {}

    train = world_model_train_builder(1, train_info_fn, optimizer=optimizer)
    data = jnp.full((2, 1), 255.0)
    updated, _, loss, *_ = train(
        jax.random.PRNGKey(0),
        (data, data, jnp.array([0, 1])),
        params,
        optimizer.init(params),
        101,
    )

    assert jnp.isfinite(loss)
    assert updated["params"]["weight"] != params["params"]["weight"]


def test_world_model_eval_builder_handles_partial_final_batch():
    from puxle.world_model import world_model_eval_builder

    def train_info_fn(params, data, next_data, action, training):
        del params, data, next_data, training
        labels = jnp.zeros((action.shape[0], 1), dtype=jnp.bool_)
        predictions = action[:, None].astype(jnp.bool_)
        return None, None, None, None, labels, None, None, predictions

    evaluate = world_model_eval_builder(train_info_fn, minibatch_size=2)
    states = jnp.zeros((4, 1), dtype=jnp.uint8)
    actions = jnp.array([0, 0, 1])

    np.testing.assert_allclose(evaluate({}, (states, actions)), 2 / 3)


def test_world_model_dataset_helpers_consume_puxle_trajectories():
    from puxle.core.trajectory import PuzzleTrajectory
    from puxle.puzzles.slidepuzzle import SlidePuzzle
    from puxle.world_model import (
        create_eval_trajectory,
        create_sample_data,
        create_shuffled_path,
    )

    state_cls = SlidePuzzle(size=3).State
    transition = PuzzleTrajectory(
        solve_configs=None,
        states=state_cls(board=jnp.arange(40, dtype=jnp.uint8).reshape(4, 2, 5)),
        move_costs=None,
        move_costs_tm1=None,
        actions=jnp.arange(6).reshape(3, 2),
        action_costs=None,
    )
    evaluation = PuzzleTrajectory(
        solve_configs=None,
        states=state_cls(board=jnp.arange(20, dtype=jnp.uint8).reshape(4, 1, 5)),
        move_costs=None,
        move_costs_tm1=None,
        actions=jnp.arange(3).reshape(3, 1),
        action_costs=None,
    )

    class PuzzleStub:
        def batched_get_random_trajectory(self, k_max, parallel, key):
            del k_max, key
            return transition if parallel == 2 else evaluation

    states, actions, next_states = create_shuffled_path(
        PuzzleStub(), 3, 2, 5, jax.random.PRNGKey(0)
    )
    eval_states, eval_actions = create_eval_trajectory(
        PuzzleStub(), 3, jax.random.PRNGKey(0)
    )

    assert jnp.array_equal(states.board, transition.states.board[:-1].reshape(6, 5)[:5])
    assert jnp.array_equal(actions, transition.actions.reshape(6)[:5])
    assert jnp.array_equal(
        next_states.board, transition.states.board[1:].reshape(6, 5)[:5]
    )
    assert jnp.array_equal(eval_states.board, evaluation.states.board.reshape(4, 5))
    assert jnp.array_equal(eval_actions, evaluation.actions.reshape(3))

    puzzle = SlidePuzzle(size=2)
    key = jax.random.PRNGKey(1)
    targets, _ = create_sample_data(puzzle, shuffle_parallel=2, key=key)
    solve_configs, _ = jax.vmap(puzzle.get_inits)(jax.random.split(key, 2))
    assert jnp.array_equal(targets.board, solve_configs.GoalSpec.board)


def test_world_model_dataset_builder_uses_actual_minibatch_yield(monkeypatch):
    from puxle.world_model import world_model_ds

    calls = []

    def fake_create_path(*args):
        calls.append(args)
        values = jnp.arange(2)
        return values, values, values

    monkeypatch.setattr(world_model_ds, "create_shuffled_path", fake_create_path)
    build_dataset = world_model_ds.get_world_model_dataset_builder(
        puzzle=object(),
        dataset_size=5,
        shuffle_parallel=1,
        shuffle_length=2,
        dataset_minibatch_size=3,
    )

    states, actions, next_states = build_dataset(jax.random.PRNGKey(0))

    assert len(calls) == 3
    assert states.shape == actions.shape == next_states.shape == (5,)


def test_world_model_safetensors_roundtrip_and_metadata_hash_for_standard_and_custom(
    monkeypatch, tmp_path
):
    """Author: tinker495.

    Why: Ensures both standard architecture models and ``architecture=None`` custom
    models round-trip losslessly via ``.safetensors`` with identical ``export_metadata`` hashes.
    """
    from puxle import WorldModelPuzzle

    monkeypatch.setattr(WorldModelPuzzle, "data_init", lambda self: None)

    std_path = tmp_path / "rubikscube.safetensors"
    std_model = WorldModelPuzzle(
        architecture="rubikscube",
        data_name="rubikscube",
        init_params=True,
        aqt_cfg=None,
    )
    std_model.save_model({"tag": "std"}, output_path=std_path)
    assert "data_path" not in std_model.metadata

    std_loaded = WorldModelPuzzle(
        architecture="rubikscube",
        data_name="rubikscube",
        path=std_path,
        aqt_cfg=None,
    )
    assert std_loaded.export_metadata() == std_model.export_metadata()
    assert std_loaded.metadata["extra"] == {"tag": "std"}
    assert "data_path" not in std_loaded.metadata

    custom_path = tmp_path / "custom.safetensors"
    custom_model = WorldModelPuzzle(
        data_path="unused",
        data_shape=(2,),
        latent_shape=(8,),
        action_size=2,
        init_params=True,
    )
    custom_model.save_model(output_path=custom_path)
    custom_loaded = WorldModelPuzzle(
        data_path="unused",
        data_shape=(2,),
        latent_shape=(8,),
        action_size=2,
        path=custom_path,
    )
    assert custom_loaded.export_metadata() == custom_model.export_metadata()


def test_world_model_load_corrupt_or_empty_checkpoint_raises_without_fallback(
    monkeypatch, tmp_path
):
    """Author: tinker495.

    Why: Verifies ``load_model`` fails fast with ``ValueError`` on corrupt or
    missing-header checkpoints instead of falling back to random initialization.
    """
    from puxle import WorldModelPuzzle

    monkeypatch.setattr(WorldModelPuzzle, "data_init", lambda self: None)
    corrupt_path = tmp_path / "corrupt.safetensors"
    corrupt_path.write_bytes(b"not a safetensors file")

    with pytest.raises(ValueError):
        WorldModelPuzzle(
            data_path="unused",
            data_shape=(2,),
            latent_shape=(8,),
            action_size=2,
            path=corrupt_path,
        )


def test_world_model_save_blocks_hf_cache_and_aqt_serving(monkeypatch, tmp_path):
    """Author: tinker495.

    Why: Prevents mutating read-only ``HF_HUB_CACHE`` snapshots and blocks
    persisting serving-converted ``aqt`` weights.
    """
    from puxle import WorldModelPuzzle

    hf_cache = tmp_path / "hf_cache"
    hf_cache.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(hf_cache))
    monkeypatch.setattr(WorldModelPuzzle, "data_init", lambda self: None)

    train_model = WorldModelPuzzle(
        data_path="unused",
        data_shape=(2,),
        latent_shape=(8,),
        action_size=2,
        init_params=True,
    )
    with pytest.raises(ValueError, match="HF_HUB_CACHE"):
        train_model.save_model(
            output_path=hf_cache / "models--org--repo" / "m.safetensors"
        )

    serving_model = WorldModelPuzzle(
        data_path="unused",
        data_shape=(2,),
        latent_shape=(8,),
        action_size=2,
        init_params=True,
        aqt_cfg="int8",
    )
    with pytest.raises(ValueError, match="AQT"):
        serving_model.save_model(output_path=tmp_path / "serving.safetensors")


def test_world_model_parse_hf_uri_validation():
    """Author: tinker495.

    Why: Validates the network-free ``hf://`` URI parser rejects path traversal,
    mismatched repository types, and non-safetensors model URIs.
    """
    from puxle.world_model import parse_hf_uri

    parsed = parse_hf_uri(
        "hf://alice/my-models@0123456789abcdef0123456789abcdef01234567/rubikscube/model.safetensors",
        expected_repo_type="model",
    )
    assert parsed.repo_id == "alice/my-models"
    assert parsed.revision == "0123456789abcdef0123456789abcdef01234567"
    assert parsed.subpath == "rubikscube/model.safetensors"

    ds_parsed = parse_hf_uri(
        "hf://datasets/alice/my-ds/rubikscube",
        expected_repo_type="dataset",
    )
    assert ds_parsed.repo_type == "dataset"
    assert ds_parsed.repo_id == "alice/my-ds"
    assert ds_parsed.revision is None
    assert ds_parsed.subpath == "rubikscube"

    for bad in (
        "hf://alice/my-models/../secret.safetensors",
        "hf://alice/my-models/sub\\file.safetensors",
        "hf://alice/my-models//file.safetensors",
        "hf://alice/my-models/model.pkl",
        "hf://datasets/alice/my-ds/model.safetensors",
    ):
        with pytest.raises(ValueError):
            parse_hf_uri(bad, expected_repo_type="model")


def test_world_model_dataset_selective_download_and_split_guard(monkeypatch, tmp_path):
    """Author: tinker495.

    Why: Confirms inference dataset downloads fetch only ``inits.npy`` and
    ``targets.npy``, training downloads include ``transition/*.npy``, and
    eval-only datasets reject ``split='train'``.
    """
    from puxle.world_model import (
        INFERENCE_DATASET_FILES,
        TRAIN_DATASET_FILES,
        download_world_model_dataset,
    )

    calls = []

    def fake_snapshot_download(*, repo_id, repo_type, revision, allow_patterns):
        calls.append((repo_id, repo_type, revision, list(allow_patterns)))
        out = tmp_path / "snapshot"
        (out / "rubikscube").mkdir(parents=True, exist_ok=True)
        return str(out)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)

    inf_dir = download_world_model_dataset("rubikscube", split="inference")
    assert inf_dir == tmp_path / "snapshot" / "rubikscube"
    assert calls[-1][3] == [f"rubikscube/{name}" for name in INFERENCE_DATASET_FILES]

    train_dir = download_world_model_dataset("rubikscube", split="train")
    assert train_dir == tmp_path / "snapshot" / "rubikscube"
    assert calls[-1][3] == [
        f"rubikscube/{name}"
        for name in (*INFERENCE_DATASET_FILES, *TRAIN_DATASET_FILES)
    ]

    with pytest.raises(ValueError, match="training split"):
        download_world_model_dataset("rubikscube_test", split="train")


def test_world_model_local_legacy_pickle_emits_deprecation_warning(
    monkeypatch, tmp_path
):
    """Author: tinker495.

    Why: Ensures quarantined local ``.pkl`` checkpoints still load with a
    ``DeprecationWarning`` while remote ``hf://`` ``.pkl`` URIs remain rejected.
    """
    import pickle

    from puxle import WorldModelPuzzle

    monkeypatch.setattr(WorldModelPuzzle, "data_init", lambda self: None)
    model = WorldModelPuzzle(
        data_path="unused",
        data_shape=(2,),
        latent_shape=(8,),
        action_size=2,
        init_params=True,
    )
    pkl_path = tmp_path / "legacy.pkl"
    with open(pkl_path, "wb") as handle:
        pickle.dump(
            {"params": jax.device_get(model.params), "metadata": {"legacy": 1}}, handle
        )

    with pytest.warns(DeprecationWarning):
        loaded = WorldModelPuzzle(
            data_path="unused",
            data_shape=(2,),
            latent_shape=(8,),
            action_size=2,
            path=pkl_path,
        )
    assert loaded.metadata == {"legacy": 1}

    with pytest.raises(ValueError):
        WorldModelPuzzle(
            data_path="unused",
            data_shape=(2,),
            latent_shape=(8,),
            action_size=2,
            path="hf://alice/repo/legacy.pkl",
        )


def test_world_model_train_cli_writes_output_without_mutating_preset(
    monkeypatch, tmp_path
):
    """Author: tinker495.

    Why: Verifies ``puxle world-model-train train --output`` writes a
    ``.safetensors`` checkpoint to the specified local path instead of mutating
    read-only preset sources or ``HF_HUB_CACHE``.
    """
    from puxle import WorldModelPresets, WorldModelPuzzle
    from puxle.cli.world_model import TrainOptions, train

    data_root = tmp_path / "data"
    trans_dir = data_root / "transition"
    trans_dir.mkdir(parents=True)
    np.save(data_root / "inits.npy", np.zeros((2, 32, 64, 3), dtype=np.uint8))
    np.save(data_root / "targets.npy", np.zeros((2, 32, 64, 3), dtype=np.uint8))
    np.save(trans_dir / "images.npy", np.zeros((2, 32, 64, 3), dtype=np.uint8))
    np.save(trans_dir / "next_images.npy", np.zeros((2, 32, 64, 3), dtype=np.uint8))
    np.save(trans_dir / "actions.npy", np.zeros((2,), dtype=np.int32))
    np.save(
        trans_dir / "eval_traj_images.npy", np.zeros((3, 32, 64, 3), dtype=np.uint8)
    )
    np.save(trans_dir / "eval_actions.npy", np.zeros((2,), dtype=np.int32))

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf_cache"))
    monkeypatch.setenv("PUXLE_HOME", str(tmp_path / "puxle_home"))

    out_path = tmp_path / "out" / "trained.safetensors"
    rc = train(
        TrainOptions(
            model="RUBIKSCUBE",
            data_dir=trans_dir,
            output=out_path,
            epochs=1,
            mini_batch_size=2,
            save_every=0,
            reset=True,
        )
    )
    assert rc == 0
    assert out_path.is_file()
    assert WorldModelPresets.RUBIKSCUBE["path"] == "rubikscube"

    reloaded = WorldModelPuzzle(
        architecture="rubikscube",
        data_path=data_root,
        path=out_path,
        aqt_cfg=None,
    )
    assert reloaded.path == str(out_path)
    assert reloaded.metadata["architecture"] == "rubikscube"
