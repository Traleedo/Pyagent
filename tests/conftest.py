"""Session-wide test switches.

Unit tests must never spawn the MCP catalog's real child servers (npx/uvx
downloads, external services). The app's boot-time seeding/reconnect thread
is therefore disabled for the whole test session — the seeding logic itself
is exercised directly (and hermetically) in test_mcp_catalog.py.
"""

import os

os.environ.setdefault("PYAGENT_MCP_CATALOG_AUTOSEED", "0")
