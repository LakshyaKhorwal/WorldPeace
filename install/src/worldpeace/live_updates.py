"""Plain-English alias for ``worldpeace.ws_hub``: keeps each player's WebSocket open and pushes them their personal view of the game.

``import worldpeace.live_updates`` gives you the very same module object as
``import worldpeace.ws_hub`` (not a copy), so every name, including private
ones, is available under both names. The original file holds the code.
"""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("worldpeace.ws_hub")
