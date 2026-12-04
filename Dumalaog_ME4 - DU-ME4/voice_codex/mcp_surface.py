"""A small MCP-compatible HTTP surface for the ME4 tools.

The full Codex checkout contains its own MCP implementation. This adapter
exposes the DU-ME 4-specific resources, tools, and prompts through the same
JSON-RPC method names so a local client can discover and call the capabilities
without coupling to the browser UI.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from .github_pages import GitHubPagesPublisher
from .rag import WorkspaceRetriever
from .web_search import WebSearch, format_search_response


class McpSurface:
    def __init__(
        self,
        *,
        repo_root: Path,
        health: Callable[[], dict],
        retriever: WorkspaceRetriever,
        web_search: WebSearch | None = None,
        publisher: GitHubPagesPublisher | None = None,
        memory=None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self._health = health
        self._retriever = retriever
        self._web_search = web_search or WebSearch()
        self._publisher = publisher or GitHubPagesPublisher()
        self._memory = memory

    def manifest(self) -> dict:
        return {
            "protocol": "mcp-jsonrpc-http-subset",
            "resources": [
                {"uri": "dume4://health", "name": "DU-ME 4 health"},
                {"uri": "dume4://workspace/recent", "name": "Recent workspace evidence"},
                {"uri": "dume4://memory/recent", "name": "Recent long-term memories"},
            ],
            "tools": [
                {"name": "web_search", "description": "Search public web results with source links."},
                {"name": "workspace_search", "description": "Retrieve bounded local workspace snippets."},
                {"name": "memory_sql", "description": "Run a bounded read-only SELECT over DU-ME 4 memory."},
                {"name": "github_pages_publish", "description": "Plan or explicitly publish a static site to GitHub Pages."},
            ],
            "prompts": [
                {"name": "research", "description": "Research a question with citations and uncertainty."},
                {"name": "reflect", "description": "Review an outcome for omissions and unsafe assumptions."},
                {"name": "publish", "description": "Prepare a GitHub Pages publication plan."},
            ],
        }

    def read_resource(self, uri: str) -> dict:
        if uri == "dume4://health":
            return self._health()
        if uri == "dume4://workspace/recent":
            return {"root": str(self.repo_root), "snippets": []}
        if uri == "dume4://memory/recent":
            items = []
            if self._memory is not None:
                items = [
                    {
                        "id": item.id,
                        "kind": item.kind,
                        "content": item.content,
                        "source": item.source,
                        "metadata": item.metadata,
                        "created_at": item.created_at,
                    }
                    for item in self._memory.recent(limit=20)
                ]
            return {"items": items}
        raise ValueError("unknown_mcp_resource")

    def call_tool(self, name: str, arguments: dict | None = None) -> dict:
        args = arguments or {}
        if name == "web_search":
            result = self._web_search.search(str(args.get("query", "")), limit=int(args.get("limit", 5)))
            return {"result": result, "text": format_search_response(result)}
        if name == "workspace_search":
            query = str(args.get("query", ""))
            chunks = self._retriever.retrieve(query, limit=int(args.get("limit", 6)))
            return {
                "result": [
                    {
                        "path": chunk.path,
                        "start_line": chunk.start_line,
                        "end_line": chunk.end_line,
                        "text": chunk.text,
                        "score": chunk.score,
                    }
                    for chunk in chunks
                ]
            }
        if name == "memory_sql":
            if self._memory is None:
                raise ValueError("memory_not_configured")
            return {"result": self._memory.query_readonly(str(args.get("sql", "")), tuple(args.get("params", ())))}
        if name == "github_pages_publish":
            owner = str(args.get("owner", ""))
            repository = str(args.get("repository", ""))
            branch = str(args.get("branch", "main"))
            root = Path(str(args.get("root", self.repo_root))).resolve()
            if not root.is_relative_to(self.repo_root):
                raise ValueError("github_pages_root_must_stay_inside_workspace")
            result = self._publisher.publish(
                root,
                owner,
                repository,
                branch=branch,
                confirm=bool(args.get("confirm", False)),
            )
            return {"result": result}
        raise ValueError("unknown_mcp_tool")

    def get_prompt(self, name: str, arguments: dict | None = None) -> dict:
        args = arguments or {}
        if name == "research":
            text = "Research the question with bounded web and workspace retrieval, cite sources, and separate evidence from inference."
        elif name == "reflect":
            text = "Review the supplied outcome for missing evidence, errors, and unsafe assumptions; propose only bounded corrections."
        elif name == "publish":
            text = "Prepare a dry-run GitHub Pages plan. Ask for explicit repository and confirmation before a side effect."
        else:
            raise ValueError("unknown_mcp_prompt")
        if args.get("question"):
            text += "\nQuestion: " + str(args["question"])
        return {"name": name, "messages": [{"role": "user", "content": {"type": "text", "text": text}}]}

    def handle(self, payload: dict) -> dict:
        method = str(payload.get("method", ""))
        params = payload.get("params") or {}
        if method == "initialize":
            result = {"protocolVersion": "2025-03-26", "serverInfo": {"name": "DU-ME 4", "version": "1.0"}, "capabilities": {"resources": {}, "tools": {}, "prompts": {}}}
        elif method == "resources/list":
            result = {"resources": self.manifest()["resources"]}
        elif method == "tools/list":
            result = {"tools": self.manifest()["tools"]}
        elif method == "prompts/list":
            result = {"prompts": self.manifest()["prompts"]}
        elif method == "resources/read":
            result = {"contents": [{"uri": params.get("uri"), "mimeType": "application/json", "text": json.dumps(self.read_resource(str(params.get("uri", ""))), ensure_ascii=False)}]}
        elif method == "tools/call":
            result = self.call_tool(str(params.get("name", "")), params.get("arguments") or {})
        elif method == "prompts/get":
            result = self.get_prompt(str(params.get("name", "")), params.get("arguments") or {})
        else:
            raise ValueError("unknown_mcp_method")
        return {"jsonrpc": "2.0", "id": payload.get("id"), "result": result}

