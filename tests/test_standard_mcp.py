import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from tooling import mcp_server


def test_local_standard_http_server_tools_and_resources():
    async def run():
        kb = SimpleNamespace(
            search_async=AsyncMock(return_value=[{"title": "营养指南", "content": "训练后适量补充蛋白质"}]),
            doc_count_async=AsyncMock(return_value=8),
        )
        mcp_server.configure(kb)
        try:
            async with mcp_server.server.session_manager.run():
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=mcp_server.http_app)) as http:
                    async with streamable_http_client("http://localhost/", http_client=http) as (read, write, _):
                        async with ClientSession(read, write) as session:
                            await session.initialize()
                            catalog = await session.list_tools()
                            assert [t.name for t in catalog.tools] == ["search_local_knowledge"]
                            result = await session.call_tool("search_local_knowledge", {"query": "蛋白质", "top_k": 2})
                            assert not result.isError and result.structuredContent["results"][0]["title"] == "营养指南"
                            stats = await session.read_resource("echomind://knowledge/stats")
                            assert json.loads(stats.contents[0].text)["total_chunks"] == 8
                            invalid = await session.call_tool("search_local_knowledge", {"query": "蛋白质", "top_k": 0})
                            assert invalid.isError
        finally:
            mcp_server.configure(None)

    asyncio.run(run())
