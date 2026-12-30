"""Playwright-based web crawler and HTML-to-Markdown cleaner for lead enrichment."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlparse, urlunparse

from bs4 import BeautifulSoup
from markdownify import markdownify as html_to_markdown
from playwright.sync_api import Browser, Page, TimeoutError as PlaywrightTimeoutError, sync_playwright

logger = logging.getLogger(__name__)

TARGET_KEYWORDS = ("about", "team", "company", "contact", "pricing", "careers")
MAX_PAGES_PER_DOMAIN = 6
MAX_CHARS_PER_PAGE = 3000
PAGE_TIMEOUT_MS = 20000
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

EMAIL_REGEX = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
LINKEDIN_REGEX = re.compile(
    r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/(?:in|company)/[a-zA-Z0-9_-]+/?",
    re.IGNORECASE,
)
BLOCKER_MARKERS = (
    "attention required! | cloudflare",
    "just a moment...",
    "verify you are human",
    "access denied",
    "enable javascript and cookies to continue",
)
IGNORED_EMAIL_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".css", ".js")


@dataclass
class CrawledPage:
    """Cleaned content and metadata for a single crawled page."""

    url: str
    markdown: str
    status_code: int | None = None


@dataclass
class DomainCrawlResult:
    """Aggregated crawl output for a single company domain."""

    domain: str
    pages: list[CrawledPage] = field(default_factory=list)
    emails: list[str] = field(default_factory=list)
    linkedin_urls: list[str] = field(default_factory=list)
    error: str | None = None


def _launch_browser(playwright_instance) -> Browser:
    """Launch headless Chromium, falling back to installed Chrome/Edge channels if needed."""
    launch_attempts = [
        {"headless": True},
        {"channel": "chrome", "headless": True},
        {"channel": "msedge", "headless": True},
    ]
    last_error: Exception | None = None
    for kwargs in launch_attempts:
        try:
            return playwright_instance.chromium.launch(**kwargs)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise RuntimeError(f"Could not launch headless Chromium/Chrome/Edge: {last_error}")


def _normalize_url(url: str) -> str:
    """Strip fragments and trailing slashes for consistent deduplication."""
    parsed = urlparse(url)
    clean_path = parsed.path.rstrip("/") or "/"
    return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), clean_path, "", "", ""))


def _same_domain(url: str, base_netloc: str) -> bool:
    """Check whether a URL belongs to the target domain (allowing www. prefix)."""
    host = urlparse(url).netloc.lower().removeprefix("www.")
    target = base_netloc.lower().removeprefix("www.")
    return host == target


def extract_contacts_from_html(html: str) -> tuple[list[str], list[str]]:
    """Extract emails (mailto: and text) and LinkedIn URLs from full raw HTML."""
    soup = BeautifulSoup(html, "html.parser")
    emails: set[str] = set()
    linkedin_urls: set[str] = set()

    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if href.lower().startswith("mailto:"):
            addr = href[7:].split("?")[0].strip().lower()
            if EMAIL_REGEX.fullmatch(addr):
                emails.add(addr)
        for match in LINKEDIN_REGEX.findall(href):
            linkedin_urls.add(match.rstrip("/"))

    text = soup.get_text(" ", strip=True)
    for match in EMAIL_REGEX.findall(text):
        lowered = match.lower()
        if not lowered.endswith(IGNORED_EMAIL_EXTENSIONS) and "example.com" not in lowered:
            emails.add(lowered)

    for match in LINKEDIN_REGEX.findall(html):
        linkedin_urls.add(match.rstrip("/"))

    return sorted(emails), sorted(linkedin_urls)


def clean_html_to_markdown(html: str, max_chars: int = MAX_CHARS_PER_PAGE) -> str:
    """Strip boilerplate tags, convert HTML to Markdown, and cap output length."""
    soup = BeautifulSoup(html, "html.parser")
    for tag_name in ("script", "style", "svg", "noscript", "iframe", "nav", "header", "footer"):
        for tag in soup.find_all(tag_name):
            tag.decompose()

    markdown = html_to_markdown(str(soup), heading_style="ATX")
    lines = [line.strip() for line in markdown.splitlines()]
    compact = "\n".join(line for line in lines if line)
    return compact[:max_chars]


def _discover_target_links(html: str, base_url: str, base_netloc: str) -> list[str]:
    """Find internal links matching target company/team/contact/pricing/careers keywords."""
    soup = BeautifulSoup(html, "html.parser")
    discovered: list[str] = []
    seen: set[str] = {_normalize_url(base_url)}

    for anchor in soup.find_all("a", href=True):
        raw_href = anchor["href"].strip()
        if not raw_href or raw_href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        full_url = _normalize_url(urljoin(base_url, raw_href))
        if not full_url.startswith(("http://", "https://")):
            continue
        if not _same_domain(full_url, base_netloc) or full_url in seen:
            continue

        path_lower = urlparse(full_url).path.lower()
        anchor_text = anchor.get_text(" ", strip=True).lower()
        if any(kw in path_lower or kw in anchor_text for kw in TARGET_KEYWORDS):
            seen.add(full_url)
            discovered.append(full_url)

    return discovered


def _looks_blocked(status_code: int | None, html: str) -> bool:
    """Detect HTTP 403/429 or common anti-bot challenge pages."""
    if status_code in (403, 429):
        return True
    lowered = html[:4000].lower()
    return any(marker in lowered for marker in BLOCKER_MARKERS)


def _fetch_page_with_retry(page: Page, url: str) -> tuple[str | None, int | None, str | None]:
    """Fetch a single URL with one retry and backoff on transient/rate-limit errors."""
    last_err: str | None = None
    for attempt in range(2):
        try:
            response = page.goto(url, wait_until="domcontentloaded", timeout=PAGE_TIMEOUT_MS)
            try:
                page.wait_for_load_state("networkidle", timeout=5000)
            except PlaywrightTimeoutError:
                pass

            status = response.status if response else None
            html = page.content()

            if status == 404:
                return None, 404, "HTTP 404 Not Found"
            if status == 429:
                last_err = "HTTP 429 Rate Limited"
                if attempt == 0:
                    time.sleep(2.0)
                    continue
                return None, 429, last_err
            if _looks_blocked(status, html):
                return None, status, f"Blocked by anti-bot challenge (status={status})"
            if status is not None and status >= 500:
                last_err = f"HTTP {status} Server Error"
                if attempt == 0:
                    time.sleep(1.5)
                    continue
                return None, status, last_err

            return html, status, None
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
            if attempt == 0:
                logger.warning("Retrying %s after error: %s", url, last_err)
                time.sleep(1.5)
                continue
    return None, None, last_err


def crawl_domain(domain: str) -> DomainCrawlResult:
    """Crawl up to 6 pages for a domain, extracting contacts and cleaned markdown."""
    clean_domain = domain.strip().lower().removeprefix("https://").removeprefix("http://").strip("/")
    homepage_url = f"https://{clean_domain}/"
    result = DomainCrawlResult(domain=clean_domain)
    all_emails: set[str] = set()
    all_linkedin: set[str] = set()

    logger.info("Starting crawl for %s", clean_domain)
    try:
        with sync_playwright() as p:
            browser = _launch_browser(p)
            context = browser.new_context(user_agent=USER_AGENT)
            page = context.new_page()

            html, status, err = _fetch_page_with_retry(page, homepage_url)
            if html is None:
                result.error = f"Homepage fetch failed: {err}"
                logger.error("Domain %s failed: %s", clean_domain, result.error)
                browser.close()
                return result

            emails, linkedin = extract_contacts_from_html(html)
            all_emails.update(emails)
            all_linkedin.update(linkedin)
            result.pages.append(
                CrawledPage(url=homepage_url, markdown=clean_html_to_markdown(html), status_code=status)
            )

            base_netloc = urlparse(page.url).netloc or clean_domain
            sub_urls = _discover_target_links(html, page.url, base_netloc)[: MAX_PAGES_PER_DOMAIN - 1]
            logger.info("Discovered %d target subpages for %s", len(sub_urls), clean_domain)

            for sub_url in sub_urls:
                sub_html, sub_status, sub_err = _fetch_page_with_retry(page, sub_url)
                if sub_html is None:
                    logger.warning("Skipping %s: %s", sub_url, sub_err)
                    continue
                sub_emails, sub_linkedin = extract_contacts_from_html(sub_html)
                all_emails.update(sub_emails)
                all_linkedin.update(sub_linkedin)
                result.pages.append(
                    CrawledPage(
                        url=sub_url,
                        markdown=clean_html_to_markdown(sub_html),
                        status_code=sub_status,
                    )
                )

            browser.close()
    except Exception as exc:  # noqa: BLE001
        result.error = str(exc)
        logger.error("Unexpected crawler failure for %s: %s", clean_domain, exc)
        return result

    result.emails = sorted(all_emails)
    result.linkedin_urls = sorted(all_linkedin)
    logger.info(
        "Finished %s: %d pages, %d emails, %d LinkedIn URLs",
        clean_domain,
        len(result.pages),
        len(result.emails),
        len(result.linkedin_urls),
    )
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    res = crawl_domain("supabase.com")
    print(f"Domain: {res.domain} | Error: {res.error}")
    print(f"Pages fetched ({len(res.pages)}): {[p.url for p in res.pages]}")
    print(f"Emails: {res.emails}")
    print(f"LinkedIn URLs: {res.linkedin_urls}")
    if res.pages:
        print(f"Homepage markdown preview (first 400 chars):\n{res.pages[0].markdown[:400]}")
