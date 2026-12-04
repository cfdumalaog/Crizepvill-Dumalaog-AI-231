from pathlib import Path

from voice_codex.github_pages import GitHubPagesPublisher, build_publish_plan


def test_github_pages_plan_excludes_sensitive_files(tmp_path: Path, monkeypatch) -> None:
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("<h1>ME4</h1>", encoding="utf-8")
    (site / "styles.css").write_text("body{}", encoding="utf-8")
    (site / "secrets.txt").write_text("must not publish", encoding="utf-8")
    (site / ".env").write_text("SECRET=value", encoding="utf-8")
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)

    plan = build_publish_plan(site, "owner", "repo")
    assert plan.files == ("index.html", "styles.css")
    publisher = GitHubPagesPublisher()
    result = publisher.publish(site, "owner", "repo")
    assert result["status"] == "confirmation_required"
    assert result["configured"] is False


def test_github_publish_needs_protected_token_after_confirmation(tmp_path: Path, monkeypatch) -> None:
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("ok", encoding="utf-8")
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    result = GitHubPagesPublisher().publish(site, "owner", "repo", confirm=True)
    assert result["error"] == "github_token_not_configured"
    assert "token" not in str(result.get("plan", "")).lower()


def test_confirmed_publish_uses_token_in_memory_and_returns_pages_url(tmp_path: Path, monkeypatch) -> None:
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("ok", encoding="utf-8")
    monkeypatch.setenv("GITHUB_TOKEN", "unit-test-token")
    publisher = GitHubPagesPublisher()
    calls = []

    def fake_request(method, path, **kwargs):
        calls.append((method, path, kwargs))
        return {}

    monkeypatch.setattr(publisher, "_request_json", fake_request)
    result = publisher.publish(site, "owner", "repo", confirm=True)
    assert result["status"] == "published"
    assert result["pages_url"] == "https://owner.github.io/repo/"
    assert any(method == "PUT" for method, _path, _kwargs in calls)
    assert not any("unit-test-token" in str(value) for value in result.values())

