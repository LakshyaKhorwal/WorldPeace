"""Plain-English alias for ``worldpeace.config``: reads the WORLDPEACE_* settings (port, database path, email mode).

``import worldpeace.settings`` gives you the very same module object as
``import worldpeace.config`` (not a copy), so every name, including private
ones, is available under both names. The original file holds the code.
"""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("worldpeace.config")
