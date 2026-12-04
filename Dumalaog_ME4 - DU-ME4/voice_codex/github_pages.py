"""Credential-gated GitHub Pages publishing for ME4.

Publishing is an explicit side effect. The default operation is a dry-run plan;
an actual publish requires an owner/repository, a configured token, and
``confirm=True``. Tokens are read only from the process environment and are
never included in returned data, logs, or error messages.
"""

from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib import request
from urllib.error import HTTPError


_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]{1,100}$")
_ALLOWED_SUFFIXES = {".html", ".css", ".js", ".json", ".svg", ".txt", ".md", ".png", ".jpg", ".jpeg", ".webp", ".ico"}
_SKIP_NAMES = {".env", ".env.local", "secrets.txt", "api_keys.json", "credentials.json"}


@dataclass(frozen=True, slots=True)
class PublishPlan:
    owner: str
    repository: str
    branch: str
    root: str
    files: tuple[str, ...]
    total_bytes: int

    def as_dict(self) -> dict:
        return {
            "owner": self.owner,
            "repository": self.repository,
            "branch": self.branch,
            "root": self.root,
            "files": list(self.files),
            "total_bytes": self.total_bytes,
        }


def validate_repository(owner: str, repository: str, branch: str = "main") -> tuple[str, str, str]:
    owner = str(owner or "").strip()
    repository = str(repository or "").strip()
    branch = str(branch or "main").strip()
    if not _REPO_RE.fullmatch(owner) or not _REPO_RE.fullmatch(repository):
        raise ValueError("invalid_github_repository")
    if not re.fullmatch(r"[A-Za-z0-9_.\-/]{1,120}", branch):
        raise ValueError("invalid_github_branch")
    return owner, repository, branch


def build_publish_plan(root: Path, owner: str, repository: str, branch: str = "main") -> PublishPlan:
    owner, repository, branch = validate_repository(owner, repository, branch)
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError("github_pages_root_not_found")
    files: list[str] = []
    total = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _ALLOWED_SUFFIXES:
            continue
        relative = path.relative_to(root)
        if any(part.startswith(".") or part.lower() in _SKIP_NAMES for part in relative.parts):
            continue
        size = path.stat().st_size
        if size > 10 * 1024 * 1024:
            raise ValueError(f"github_pages_file_too_large:{relative.as_posix()}")
        files.append(relative.as_posix())
        total += size
    if not files:
        raise ValueError("github_pages_no_publishable_files")
    return PublishPlan(owner, repository, branch, str(root), tuple(files), total)


class GitHubPagesPublisher:
    def __init__(self, *, token_env: str = "GITHUB_TOKEN", api_base: str = "https://api.github.com") -> None:
        self.token_env = token_env
        self.api_base = api_base.rstrip("/")

    def configured(self) -> bool:
        return bool(os.getenv(self.token_env))

    def plan(self, root: Path, owner: str, repository: str, branch: str = "main") -> dict:
        try:
            plan = build_publish_plan(root, owner, repository, branch)
        except ValueError as exc:
            return {"ok": False, "error": str(exc), "configured": self.configured()}
        return {"ok": True, "status": "confirmation_required", "configured": self.configured(), "plan": plan.as_dict()}

    def publish(
        self,
        root: Path,
        owner: str,
        repository: str,
        *,
        branch: str = "main",
        confirm: bool = False,
        commit_message: str = "Publish DU-ME 4 site",
    ) -> dict:
        planned = self.plan(root, owner, repository, branch)
        if not planned.get("ok"):
            return planned
        if not confirm:
            return planned
        token = os.getenv(self.token_env)
        if not token:
            return {
                "ok": False,
                "status": "blocked",
                "error": "github_token_not_configured",
                "configured": False,
                "plan": planned["plan"],
            }
        plan = planned["plan"]
        root_path = Path(plan["root"])
        uploaded = []
        for relative in plan["files"]:
            content = base64.b64encode((root_path / relative).read_bytes()).decode("ascii")
            path = "/repos/{owner}/{repo}/contents/{path}".format(
                owner=plan["owner"], repo=plan["repository"], path=relative
            )
            existing = self._request_json("GET", path, token=token, allow_404=True)
            body = {"message": commit_message, "content": content, "branch": plan["branch"]}
            if isinstance(existing, dict) and existing.get("sha"):
                body["sha"] = existing["sha"]
            self._request_json("PUT", path, token=token, payload=body)
            uploaded.append(relative)
        pages_path = f"/repos/{plan['owner']}/{plan['repository']}/pages"
        pages = self._request_json(
            "POST",
            pages_path,
            token=token,
            payload={"source": {"branch": plan["branch"], "path": "/"}},
            allow_4xx=True,
        )
        return {
            "ok": True,
            "status": "published",
            "repository": f"{plan['owner']}/{plan['repository']}",
            "branch": plan["branch"],
            "uploaded_files": uploaded,
            "pages": pages,
            "pages_url": f"https://{plan['owner']}.github.io/{plan['repository']}/",
        }

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        token: str,
        payload: dict | None = None,
        allow_404: bool = False,
        allow_4xx: bool = False,
    ) -> dict:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        req = request.Request(
            self.api_base + path,
            data=body,
            method=method,
            headers={
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
                "User-Agent": "DU-ME-4-GitHub-Publisher/1.0",
            },
        )
        try:
            with request.urlopen(req, timeout=20.0) as response:
                raw = response.read().decode("utf-8", errors="replace")
        except HTTPError as exc:
            if allow_404 and getattr(exc, "code", None) == 404:
                return {}
            if allow_4xx and 400 <= int(getattr(exc, "code", 0)) < 500:
                return {"ok": False, "provider_status": int(exc.code)}
            raise RuntimeError(f"github_request_failed:{method}:{path.split('?')[0]}") from exc
        except Exception as exc:
            raise RuntimeError(f"github_request_failed:{method}:{path.split('?')[0]}") from exc
        try:
            value = json.loads(raw) if raw else {}
        except json.JSONDecodeError as exc:
            raise RuntimeError("github_invalid_json_response") from exc
        return value if isinstance(value, dict) else {"value": value}

