"""Plain-English alias for ``worldpeace.scheduler``: background loop that runs each session: +1 AP, Jury votes and emails.

``import worldpeace.session_timer`` gives you the very same module object as
``import worldpeace.scheduler`` (not a copy), so every name, including private
ones, is available under both names. The original file holds the code.
"""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("worldpeace.scheduler")
