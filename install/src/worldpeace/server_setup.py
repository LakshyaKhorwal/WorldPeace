"""Plain-English alias for ``worldpeace.app``: builds the server: wires database, clock, email bot, live updates and the web page together.

``import worldpeace.server_setup`` gives you the very same module object as
``import worldpeace.app`` (not a copy), so every name, including private
ones, is available under both names. The original file holds the code.
"""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("worldpeace.app")
