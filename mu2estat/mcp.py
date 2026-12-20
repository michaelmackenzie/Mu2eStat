"""`python -m mu2estat.mcp`: start the MCP server (see mcp_server.py)."""
import sys

from .mcp_server import main

if __name__ == "__main__":
    sys.exit(main())
