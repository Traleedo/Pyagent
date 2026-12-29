"""Real MCP server over the official SDK v2 (MCPServer) for the transport check."""
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("demo-tools")


@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@mcp.tool()
def greet(name: str) -> str:
    """Greet someone by name."""
    return f"你好，{name}！这是来自官方 SDK MCP 服务器的问候。"


if __name__ == "__main__":
    mcp.run()
