"""Task registry. Importing this module registers every task of the project with Gymnasium.

Isaac Lab imports it through the ``isaaclab.tasks`` entry point in ``pyproject.toml``.
"""

from . import pick_place  # noqa: F401  (registers "UR7e-PickPlace")
