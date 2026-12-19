"""Plain-English alias for ``worldpeace.models``: the shapes of game data: config, actions, what each player may see, saved games.

``import worldpeace.data_shapes`` gives you the very same module object as
``import worldpeace.models`` (not a copy), so every name, including private
ones, is available under both names. The original file holds the code.
"""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("worldpeace.models")
