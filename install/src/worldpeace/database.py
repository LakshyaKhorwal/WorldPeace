"""Plain-English alias for ``worldpeace.storage``: saves games to the SQLite file so they survive a restart, plus the audit log.

``import worldpeace.database`` gives you the very same module object as
``import worldpeace.storage`` (not a copy), so every name, including private
ones, is available under both names. The original file holds the code.
"""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("worldpeace.storage")
