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

PuzzleMetadata
--------------

``Puzzle.export_metadata()`` returns a :class:`PuzzleMetadata` with the puzzle family, the
action count and every setting needed to interpret its states, actions and goals.
The configuration is a read-only snapshot. ``to_dict()`` returns independent JSON
containers and ``from_dict()`` restores the snapshot.

For PDDL, ``grounded_atoms[i]`` identifies state bit ``i``. Cayley records the
shape and values of its generators in action order. World models record their
autoencoder and transition implementations, the SHA-256 digest of the active
Flax variables, and the inverse action map (``None`` for one-way models).
Classes and named functions are identified by their qualified names.
Partial factories also include their bound JSON arguments. For closures,
stateful callable objects, or custom implementations that change under the
same name, pass a stable ``ae_implementation_id`` or ``wm_implementation_id``
when constructing the puzzle.

.. autoclass:: puxle.core.puzzle_base.PuzzleMetadata
   :members:
   :no-index:
