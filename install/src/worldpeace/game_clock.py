"""Plain-English alias for ``worldpeace.clock``: the real clock, plus a fake one tests can fast-forward.

``import worldpeace.game_clock`` gives you the very same module object as
``import worldpeace.clock`` (not a copy), so every name, including private
ones, is available under both names. The original file holds the code.
"""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("worldpeace.clock")
