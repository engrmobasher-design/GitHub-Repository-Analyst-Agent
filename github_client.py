"""Small, cached client for the GitHub public REST API."""

from __future__ import annotations

import base64
import binascii
import re
import time
from typing import Any
from urllib.parse import urlparse

import requests

API_ROOT = "https://api.github.com"
CACHE_TTL_SECONDS = 600
TIMEOUT_SECONDS = 15

_OWNER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_REPO_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")


class GitHubError(Exception):
    """A GitHub problem with a message that is safe to show to the user."""


def parse_repo_url(url: str) -> tuple[str, str]:
    """Return (owner, repo) from a GitHub URL or an 'owner/repo' string."""
    text = (url or "").strip()
    if not text:
        raise GitHubError("Enter a GitHub repository URL.")

    if text.startswith("git@github.com:"):
        path = text.split(":", 1)[1]
    elif "://" in text or text.lower().startswith(("github.com/", "www.github.com/")):
        parsed = urlparse(text if "://" in text else f"https://{text}")
        if parsed.scheme not in ("http", "https") or (parsed.hostname or "") not in (
            "github.com",
            "www.github.com",
        ):
            raise GitHubError("Only github.com repository URLs are supported.")
        path = parsed.path
    else:
        path = text

    parts = [part for part in path.split("/") if part]
    if len(parts) < 2:
        raise GitHubError("The URL must look like https://github.com/owner/repository.")

    owner, repo = parts[0], parts[1].removesuffix(".git")
    if not _OWNER_RE.match(owner) or not _REPO_RE.match(repo) or repo in (".", ".."):
        raise GitHubError("That owner or repository name is not valid.")
    return owner, repo


class GitHubClient:
    """Fetches repository data. Results are cached to save the rate limit."""

    def __init__(self, token: str | None = None) -> None:
        self._session = requests.Session()
        self._session.headers.update(
            {"Accept": "application/vnd.github+json", "User-Agent": "RepoPilot-AI"}
        )
        if token:  # Optional: only raises the hourly limit.
            self._session.headers["Authorization"] = f"Bearer {token}"
        self._cache: dict[str, tuple[float, Any]] = {}
        self.rate_remaining: str | None = None

    def _get(self, path: str) -> tuple[Any, bool]:
        """Return (json_data, served_from_cache). data is None on HTTP 404."""
        cached = self._cache.get(path)
        if cached and time.time() - cached[0] < CACHE_TTL_SECONDS:
            return cached[1], True

        try:
            response = self._session.get(f"{API_ROOT}{path}", timeout=TIMEOUT_SECONDS)
        except requests.Timeout as exc:
            raise GitHubError("GitHub took too long to respond. Please try again.") from exc
        except requests.RequestException as exc:
            raise GitHubError("Could not connect to GitHub. Check your connection.") from exc

        self.rate_remaining = response.headers.get("X-RateLimit-Remaining")
        status = response.status_code

        if status == 404:
            return None, False
        if status in (403, 429):
            if self.rate_remaining == "0":
                reset = response.headers.get("X-RateLimit-Reset", "")
                wait = ""
                if reset.isdigit():
                    minutes = max(1, int((int(reset) - time.time()) // 60) + 1)
                    wait = f" Try again in about {minutes} minute(s)."
                raise GitHubError(f"GitHub's hourly rate limit is used up.{wait}")
            if status == 429 or response.headers.get("Retry-After"):
                raise GitHubError("GitHub is throttling requests. Wait a minute and retry.")
            raise GitHubError("GitHub refused access to this repository.")
        if status == 401:
            raise GitHubError("The optional GITHUB_TOKEN is invalid. Fix or remove it.")
        if status >= 400:
            raise GitHubError(f"GitHub returned an error (HTTP {status}).")

        try:
            data = response.json()
        except ValueError as exc:
            raise GitHubError("GitHub returned an unreadable response.") from exc

        self._cache[path] = (time.time(), data)
        return data, False

    def get_repository(self, owner: str, repo: str) -> tuple[dict, bool]:
        data, cached = self._get(f"/repos/{owner}/{repo}")
        if data is None:
            raise GitHubError("Repository not found. It may be private or misspelled.")
        if data.get("private"):
            raise GitHubError("Only public repositories are supported.")
        info = {
            "name": data.get("name", repo),
            "full_name": data.get("full_name", f"{owner}/{repo}"),
            "description": data.get("description") or "No description provided.",
            "stars": data.get("stargazers_count", 0),
            "forks": data.get("forks_count", 0),
            # GitHub counts open pull requests in this number too.
            "open_issues": data.get("open_issues_count", 0),
            "owner": (data.get("owner") or {}).get("login", owner),
            "url": data.get("html_url", f"https://github.com/{owner}/{repo}"),
            "default_branch": data.get("default_branch", ""),
            "license": (data.get("license") or {}).get("name") or "Not detected",
            "updated_at": (data.get("pushed_at") or "")[:10],
            "archived": bool(data.get("archived")),
        }
        return info, cached

    def get_languages(self, owner: str, repo: str) -> tuple[list[dict], bool]:
        data, cached = self._get(f"/repos/{owner}/{repo}/languages")
        data = data or {}
        total = sum(data.values())
        languages = [
            {"language": name, "bytes": size, "percent": round(size * 100 / total, 2)}
            for name, size in sorted(data.items(), key=lambda item: -item[1])
            if total
        ]
        return languages, cached

    def get_readme(self, owner: str, repo: str) -> tuple[str | None, bool]:
        """Return the decoded README text, or None if there is no README."""
        data, cached = self._get(f"/repos/{owner}/{repo}/readme")
        if data is None:
            return None, cached
        if data.get("encoding") != "base64" or not data.get("content"):
            raise GitHubError("The README is too large to read through this API.")
        try:
            raw = base64.b64decode(data["content"])
        except (binascii.Error, ValueError) as exc:
            raise GitHubError("The README could not be decoded.") from exc
        return raw.decode("utf-8", errors="replace"), cached
