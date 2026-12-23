Core Framework (``puxle.core``)
================================

The core module provides the base classes and data structures for creating
puzzle environments in PuXle.

.. automodule:: puxle.core
   :no-members:

Puzzle
------

.. autoclass:: puxle.core.puzzle_base.Puzzle
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__
   :no-index:

Action sequence costs
---------------------

A puzzle whose moves form a left-invariant group states one rule,
``Puzzle.identity_predicate``: whether the actions between two states amount to doing
nothing. ``Puzzle.build_subword_costs()`` is common to all of them. It searches short routes
once and returns a :class:`~puxle.core.subword_costs.SubwordCosts` that prices every short
run of actions in a batch of sequences: ``0`` for actions that cancel out, the optimal cost
within the radius, and the played cost beyond it. Other puzzles keep the predicate ``None``
and raise ``ValueError``.

.. autoclass:: puxle.core.subword_costs.SubwordCosts
   :members:
   :special-members: __call__
   :no-index:

PuzzleMetadata
--------------

``Puzzle.export_metadata()`` returns a :class:`PuzzleMetadata` with the puzzle family, the
action count and every setting needed to interpret its states, actions and goals.
The configuration is a read-only snapshot. ``to_dict()`` returns independent JSON
containers and ``from_dict()`` restores the snapshot.

For PDDL, ``grounded_atoms[i]`` identifies state bit ``i``. Cayley records the
shape and values of its generators in action order. World models record their
autoencoder, transition and normalization implementations, the SHA-256 digest
of the active Flax variables, and the inverse action map (``None`` for one-way
models). Normalization names resolve to their registered factories, so ``None``
and ``"batch"`` have the same identity.

Classes and named functions are identified by their qualified names. Partial
factories also include their bound JSON arguments and type-valued keywords,
so changing a normalization setting such as ``epsilon`` changes the metadata.
For opaque factories such as closures or stateful callable objects, or for
custom implementations that change under the same name, pass a stable
``ae_implementation_id``, ``wm_implementation_id``, or ``norm_implementation_id``
when constructing the puzzle. Change the explicit ID whenever the corresponding
implementation or its configuration changes.

.. autoclass:: puxle.core.puzzle_base.PuzzleMetadata
   :members:
   :no-index:
