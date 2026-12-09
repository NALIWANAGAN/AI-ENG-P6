from fastmcp import FastMCP

from core.settings import settings


def create_mcp_server(name: str | None = None) -> FastMCP:
    """Create the root FastMCP server that mounts domain tool sub-servers."""
    return FastMCP(name=name or f"{settings.APP_NAME}-mcp")


rag_mcp: FastMCP = create_mcp_server()
mcp_http_app = rag_mcp.http_app(path="/")
