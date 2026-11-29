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
``to_dict()`` and ``from_dict()`` convert it to and from JSON values.

.. autoclass:: puxle.core.puzzle_base.PuzzleMetadata
   :members:
   :no-index:
