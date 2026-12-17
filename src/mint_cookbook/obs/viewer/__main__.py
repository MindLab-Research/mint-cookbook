"""``python -m mint_cookbook.obs.viewer``: the same entry point as the ``mint-obs`` command."""

import sys

from .cli import main

sys.exit(main())
