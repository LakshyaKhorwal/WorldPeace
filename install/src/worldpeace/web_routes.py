"""Plain-English alias for ``worldpeace.api``: the web addresses the browser calls (create, join, act, vote, live updates).

``import worldpeace.web_routes`` gives you the very same module object as
``import worldpeace.api`` (not a copy), so every name, including private
ones, is available under both names. The original file holds the code.
"""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("worldpeace.api")
