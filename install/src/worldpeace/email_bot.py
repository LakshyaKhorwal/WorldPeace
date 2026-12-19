"""Plain-English alias for ``worldpeace.notifier``: the optional one-line email sent when a player gains a point at a new session.

``import worldpeace.email_bot`` gives you the very same module object as
``import worldpeace.notifier`` (not a copy), so every name, including private
ones, is available under both names. The original file holds the code.
"""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("worldpeace.notifier")
