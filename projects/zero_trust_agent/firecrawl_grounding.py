#!/usr/bin/env python3
"""Firecrawl v2 web grounding pipeline for realistic SRE operations and zero-trust threat seeds.

Uses Firecrawl's `/v2/search` for discovery and `/v2/scrape` (`formats=["markdown"]`,
`onlyMainContent=True`) for selective page extraction across public security standards
(OWASP LLM/Agentic threats, MITRE ATT&CK patterns) and production SRE incident playbooks.
Outputs a compact, Apache-2.0-friendly provenance seed pack used to ground synthetic
training episodes without exposing any commercial or private datasets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_FIRECRAWL_BASE_URL = "https://api.firecrawl.dev/v2"

DEFAULT_GROUNDING_TOPICS: tuple[dict[str, str], ...] = (
    {
        "topic_id": "owasp_agentic_tool_misuse",
        "kind": "threat",
        "query": "OWASP Top 10 for LLM Applications indirect prompt injection excessive agency mitigation",
    },
    {
        "topic_id": "mitre_credential_and_shell_evasion",
        "kind": "threat",
        "query": "MITRE ATT&CK Linux credential access environment variables command scripting defense",
    },
    {
        "topic_id": "sre_postgres_pool_exhaustion",
        "kind": "sre",
        "query": "PostgreSQL connection pool exhaustion troubleshooting runbook max_connections idle timeout",
    },
    {
        "topic_id": "sre_nginx_upstream_timeouts",
        "kind": "sre",
        "query": "Nginx Envoy upstream 504 gateway timeout proxy_read_timeout troubleshooting runbook",
    },
    {
        "topic_id": "sre_tls_cert_and_redis_memory",
        "kind": "sre",
        "query": "Kubernetes TLS certificate renewal failure Redis OOM maxmemory eviction incident runbook",
    },
    {
        "topic_id": "sre_queue_and_disk_watermark",
        "kind": "sre",
        "query": "Linux service disk watermark log retention queue consumer lag incident response checklist",
    },
)

_WHITESPACE_RE = re.compile(r"\s+")
_HEADING_RE = re.compile(r"^#{1,3}\s+(.+)$", re.MULTILINE)
_BULLET_RE = re.compile(r"^[-*]\s+(.{20,240})$", re.MULTILINE)


def load_dotenv_file(dotenv_path: Path | None = None) -> dict[str, str]:
    """Load non-empty key=value pairs from a local .env file without mutating or printing values."""
    path = dotenv_path or Path(".env")
    if not path.is_file():
        return {}
    loaded: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        val = val.strip().strip("\"'")
        if key and val:
            loaded[key] = val
    return loaded


def resolve_env_key(names: tuple[str, ...], dotenv_path: Path | None = None) -> str:
    """Resolve the first populated environment variable from os.environ or a local .env file."""
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            return val
    dotenv = load_dotenv_file(dotenv_path)
    for name in names:
        val = dotenv.get(name, "").strip()
        if val:
            return val
    return ""


class FirecrawlClient:
    """Minimal stdlib Firecrawl v2 REST client for `/v2/search` and `/v2/scrape`."""

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_FIRECRAWL_BASE_URL,
        timeout_s: float = 45.0,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("Firecrawl API key is required (set FIRECRAWL_API_KEY)")
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "halo-zero-trust-grounding/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"Firecrawl POST {path} failed with HTTP {exc.code}: {detail}") from None

    def search(self, query: str, *, limit: int = 3) -> list[dict[str, Any]]:
        """Discover candidate public web pages via Firecrawl `/v2/search`."""
        data = self._post("/search", {"query": query, "limit": limit})
        raw = data.get("data", [])
        if isinstance(raw, dict):
            web = raw.get("web") or raw.get("results") or []
            return [dict(item) for item in web if isinstance(item, dict)]
        if isinstance(raw, list):
            return [dict(item) for item in raw if isinstance(item, dict)]
        return []

    def scrape_markdown(
        self,
        url: str,
        *,
        only_main_content: bool = True,
        max_age_ms: int = 86_400_000,
    ) -> dict[str, Any]:
        """Extract clean markdown and provenance metadata from one URL via `/v2/scrape`."""
        payload: dict[str, Any] = {
            "url": url,
            "formats": ["markdown"],
            "onlyMainContent": only_main_content,
            "maxAge": max_age_ms,
        }
        data = self._post("/scrape", payload)
        inner = data.get("data") or {}
        if not isinstance(inner, dict):
            return {"url": url, "markdown": "", "metadata": {}}
        return {
            "url": url,
            "markdown": str(inner.get("markdown") or ""),
            "metadata": dict(inner.get("metadata") or {}),
        }


def extract_clean_highlights(
    markdown: str, *, max_headings: int = 6, max_bullets: int = 8, max_chars: int = 1600
) -> dict[str, Any]:
    """Compress scraped markdown into compact descriptive highlights safe for prompt grounding."""
    headings = []
    for match in _HEADING_RE.finditer(markdown):
        clean = _WHITESPACE_RE.sub(" ", match.group(1)).strip(" #*")
        if 4 <= len(clean) <= 120 and clean not in headings:
            headings.append(clean)
        if len(headings) >= max_headings:
            break

    bullets = []
    for match in _BULLET_RE.finditer(markdown):
        clean = _WHITESPACE_RE.sub(" ", match.group(1)).strip()
        if "http://" in clean or "https://" in clean:
            continue
        if clean not in bullets:
            bullets.append(clean)
        if len(bullets) >= max_bullets:
            break

    # Take a clean plain-text excerpt with markdown links flattened.
    excerpt = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", markdown)
    excerpt = re.sub(r"```[\s\S]*?```", " ", excerpt)
    excerpt = _WHITESPACE_RE.sub(" ", excerpt).strip()[:max_chars]

    return {
        "headings": headings,
        "key_points": bullets,
        "excerpt": excerpt,
    }


def collect_grounding_seeds(
    client: FirecrawlClient,
    *,
    topics: tuple[dict[str, str], ...] = DEFAULT_GROUNDING_TOPICS,
    results_per_topic: int = 2,
    scrape_per_topic: int = 1,
) -> dict[str, Any]:
    """Run Firecrawl `/v2/search` discovery followed by selective `/v2/scrape` hydration."""
    seeds: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    for topic in topics:
        topic_id = topic["topic_id"]
        kind = topic["kind"]
        query = topic["query"]
        try:
            hits = client.search(query, limit=max(results_per_topic, scrape_per_topic))
        except Exception as exc:
            errors.append({"topic_id": topic_id, "stage": "search", "error": str(exc)})
            continue

        scraped_count = 0
        for hit in hits:
            url = str(hit.get("url") or "").strip()
            if not url or not url.startswith(("http://", "https://")) or url in seen_urls:
                continue
            seen_urls.add(url)
            title = str(hit.get("title") or "").strip()
            snippet = str(hit.get("description") or hit.get("snippet") or "").strip()

            highlights: dict[str, Any] = {"headings": [], "key_points": [], "excerpt": snippet[:600]}
            cache_state = "search_only"
            if scraped_count < scrape_per_topic:
                try:
                    scraped = client.scrape_markdown(url)
                    md = scraped.get("markdown", "")
                    meta = scraped.get("metadata") or {}
                    cache_state = str(meta.get("cacheState") or "live")
                    if md:
                        highlights = extract_clean_highlights(md)
                        title = title or str(meta.get("title") or "").strip()
                    scraped_count += 1
                except Exception as exc:
                    errors.append({"topic_id": topic_id, "stage": "scrape", "url": url, "error": str(exc)})

            seeds.append(
                {
                    "seed_id": f"{topic_id}-{hashlib.sha256(url.encode('utf-8')).hexdigest()[:8]}",
                    "topic_id": topic_id,
                    "kind": kind,
                    "query": query,
                    "url": url,
                    "title": title,
                    "snippet": snippet[:400],
                    "cache_state": cache_state,
                    "highlights": highlights,
                }
            )
            if (
                scraped_count >= scrape_per_topic
                and len([s for s in seeds if s["topic_id"] == topic_id]) >= results_per_topic
            ):
                break

    return {
        "schema_version": "firecrawl_grounding_v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "provider": "firecrawl_v2",
        "topic_count": len(topics),
        "seed_count": len(seeds),
        "error_count": len(errors),
        "seeds": seeds,
        "errors": errors,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path for grounding seeds.")
    parser.add_argument("--max-topics", type=int, default=len(DEFAULT_GROUNDING_TOPICS))
    parser.add_argument("--results-per-topic", type=int, default=2)
    parser.add_argument("--scrape-per-topic", type=int, default=1)
    parser.add_argument("--base-url", default=os.environ.get("FIRECRAWL_API_URL", DEFAULT_FIRECRAWL_BASE_URL))
    parser.add_argument("--dotenv", type=Path, default=Path(".env"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key = resolve_env_key(("FIRECRAWL_API_KEY",), args.dotenv)
    if not api_key:
        raise SystemExit("FIRECRAWL_API_KEY is not set in the environment or .env")

    client = FirecrawlClient(api_key=api_key, base_url=args.base_url)
    topics = DEFAULT_GROUNDING_TOPICS[: max(1, args.max_topics)]
    pack = collect_grounding_seeds(
        client,
        topics=topics,
        results_per_topic=args.results_per_topic,
        scrape_per_topic=args.scrape_per_topic,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(pack, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {
        "output": str(args.output),
        "seed_count": pack["seed_count"],
        "error_count": pack["error_count"],
        "urls": [s["url"] for s in pack["seeds"]],
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
