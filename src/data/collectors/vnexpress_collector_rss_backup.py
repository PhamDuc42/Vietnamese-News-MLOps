
import argparse
import json
import logging
import re
import time
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import feedparser
import requests
from bs4 import BeautifulSoup


PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = PROJECT_ROOT / "data" / "external" / "vnexpress" / "raw"

RSS_FEEDS = {
    "latest": {
        "name": "Tin mới nhất",
        "url": "https://vnexpress.net/rss/tin-moi-nhat.rss",
    },
    "the-gioi": {
        "name": "Thế giới",
        "url": "https://vnexpress.net/rss/the-gioi.rss",
    },
    "kinh-doanh": {
        "name": "Kinh doanh",
        "url": "https://vnexpress.net/rss/kinh-doanh.rss",
    },
    "khoa-hoc-cong-nghe": {
        "name": "Khoa học - Công nghệ",
        "url": "https://vnexpress.net/rss/khoa-hoc-cong-nghe.rss",
    },
    "bat-dong-san": {
        "name": "Bất động sản",
        "url": "https://vnexpress.net/rss/bat-dong-san.rss",
    },
    "phap-luat": {
        "name": "Pháp luật",
        "url": "https://vnexpress.net/rss/phap-luat.rss",
    },
    "giao-duc": {
        "name": "Giáo dục",
        "url": "https://vnexpress.net/rss/giao-duc.rss",
    },
    "doi-song": {
        "name": "Đời sống",
        "url": "https://vnexpress.net/rss/gia-dinh.rss",
    },
}

CATEGORY_MAP = {
    "Thời sự": "Thời sự",
    "Thế giới": "Thế giới",
    "Kinh doanh": "Kinh doanh",
    "Khoa học công nghệ": "Khoa học - Công nghệ",
    "Khoa học - Công nghệ": "Khoa học - Công nghệ",
    "Bất động sản": "Bất động sản",
    "Sức khỏe": "Sức khỏe",
    "Thể thao": "Thể thao",
    "Giải trí": "Giải trí",
    "Pháp luật": "Pháp luật",
    "Giáo dục": "Giáo dục",
    "Đời sống": "Đời sống",
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"
    )
}

CAPTION_PATTERNS = [
    r"^người đẹp trong bộ ảnh\b",
    r"^.+ trong một buổi\b",
    r"^.+ tại buổi\b",
    r"^.+ trong trang phục\b",
]

CAPTION_REGEX = re.compile(
    "|".join(CAPTION_PATTERNS),
    re.IGNORECASE,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def normalize_text(value):
    if not value:
        return ""

    return re.sub(r"\s+", " ", value).strip()


def normalize_url(url):
    """
    Chuẩn hóa URL để phát hiện một bài báo xuất hiện
    trong nhiều RSS khác nhau.
    """
    if not url:
        return ""

    parsed = urlparse(url.strip())

    hostname = (parsed.hostname or "").lower()

    if hostname == "www.vnexpress.net":
        hostname = "vnexpress.net"

    path = parsed.path.rstrip("/")

    return urlunparse((
        parsed.scheme.lower() or "https",
        hostname,
        path,
        "",
        "",
        "",
    ))


def get_jsonld_objects(soup):
    objects = []

    for script in soup.find_all(
        "script",
        type="application/ld+json",
    ):
        raw = script.string or script.get_text()

        if not raw:
            continue

        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            continue

        def walk(item):
            if isinstance(item, dict):
                objects.append(item)

                for value in item.values():
                    walk(value)

            elif isinstance(item, list):
                for value in item:
                    walk(value)

        walk(data)

    return objects


def extract_metadata(soup):
    article_data = None
    breadcrumb_names = []

    jsonld_objects = get_jsonld_objects(soup)

    for obj in jsonld_objects:
        obj_type = obj.get("@type", [])

        if isinstance(obj_type, str):
            obj_type = [obj_type]

        if "NewsArticle" in obj_type or "Article" in obj_type:
            article_data = obj
            break

    for obj in jsonld_objects:
        obj_type = obj.get("@type", [])

        if isinstance(obj_type, str):
            obj_type = [obj_type]

        if "BreadcrumbList" not in obj_type:
            continue

        elements = obj.get("itemListElement", [])
        names = []

        for element in elements:
            if not isinstance(element, dict):
                continue

            name = element.get("name")

            if not name:
                item = element.get("item", {})

                if isinstance(item, dict):
                    name = item.get("name")

            if name:
                names.append(normalize_text(name))

        if names:
            breadcrumb_names = names
            break

    section = None

    if article_data:
        sections = article_data.get("articleSection", [])

        if isinstance(sections, str):
            sections = [sections]

        if sections:
            section = normalize_text(sections[0])

    # Ưu tiên category cấp cao nhất trong breadcrumb.
    if len(breadcrumb_names) >= 2:
        section = breadcrumb_names[1]

    author = None
    published_at = None

    if article_data:
        author_data = article_data.get("author")

        if isinstance(author_data, dict):
            author = author_data.get("name")

        elif isinstance(author_data, list):
            names = [
                item.get("name")
                for item in author_data
                if isinstance(item, dict) and item.get("name")
            ]

            author = ", ".join(names) if names else None

        published_at = (
            article_data.get("datePublished")
            or article_data.get("dateCreated")
        )

    return {
        "source_category": section,
        "breadcrumbs": breadcrumb_names,
        "author": normalize_text(author) if author else None,
        "published_at": published_at,
    }


def is_caption(text):
    return (
        len(text) <= 140
        and CAPTION_REGEX.search(text) is not None
    )


def extract_article_text(soup):
    article = soup.find(
        "article",
        class_=lambda classes: (
            classes and "fck_detail" in classes
        ),
    )

    if article is None:
        return None

    paragraphs = []
    seen = set()

    for paragraph in article.find_all("p"):
        if paragraph.find_parent("figure"):
            continue

        classes = paragraph.get("class", [])

        if any(
            cls.lower() in {
                "image",
                "description",
                "note-text",
                "note-img-text",
            }
            for cls in classes
        ):
            continue

        if paragraph.find_parent(
            class_=re.compile(
                r"note-text|note-img-text|wrap_video|"
                r"box_embed_video_parent|box_img_video|"
                r"media_content|videoContainter|"
                r"action_thumb",
                re.I,
            )
        ):
            continue

        hidden_parent = paragraph.find_parent(
            style=re.compile(
                r"display\s*:\s*none",
                re.I,
            )
        )

        if hidden_parent:
            continue

        text = normalize_text(
            paragraph.get_text(" ", strip=True)
        )

        if not text:
            continue

        if is_caption(text):
            continue

        style = (paragraph.get("style") or "").lower()

        if (
            "text-align:right" in style
            or "text-align: right" in style
        ):
            if len(text) <= 100:
                continue

        fingerprint = hashlib.sha256(
            text.casefold().encode("utf-8")
        ).hexdigest()

        if fingerprint in seen:
            continue

        seen.add(fingerprint)
        paragraphs.append(text)

    if not paragraphs:
        return None

    return "\n".join(paragraphs)


def parse_article(session, entry):
    url = entry.get("link", "").strip()

    if not url:
        raise ValueError("RSS entry has no URL")

    if urlparse(url).hostname not in {
        "vnexpress.net",
        "www.vnexpress.net",
    }:
        raise ValueError("URL is not a VnExpress article")

    response = session.get(url, timeout=30)
    response.raise_for_status()

    soup = BeautifulSoup(response.content, "lxml")

    metadata = extract_metadata(soup)
    content = extract_article_text(soup)

    if not content:
        raise ValueError("Cannot extract article body")

    title = normalize_text(
        entry.get("title")
        or (soup.title.get_text() if soup.title else "")
    )

    if not title:
        raise ValueError("Article has no title")

    source_category = metadata["source_category"]
    mapped_label = CATEGORY_MAP.get(source_category)

    description_html = entry.get("summary", "")

    description = normalize_text(
        BeautifulSoup(
            description_html,
            "lxml",
        ).get_text(" ")
    )

    return {
        "title": title,
        "text": content,
        "description": description,
        "source": "VnExpress",
        "source_category": source_category,
        "mapped_label": mapped_label,
        "status": "MAPPED" if mapped_label else "NEEDS_REVIEW",
        "url": url,
        "published_at": (
            metadata["published_at"]
            or entry.get("published", "")
        ),
        "author": metadata["author"],
        "breadcrumbs": metadata["breadcrumbs"],
        "collected_at": datetime.now(timezone.utc).isoformat(),
    }


def fetch_feed(session, rss_url):
    response = session.get(rss_url, timeout=30)
    response.raise_for_status()

    feed = feedparser.parse(response.content)

    if not feed.entries:
        raise RuntimeError(
            f"RSS feed contains no entries: {rss_url}"
        )

    return feed


def collect_from_feed(
    session,
    category_key,
    feed_config,
    limit,
    delay,
    seen_urls,
):
    rss_url = feed_config["url"]
    category_name = feed_config["name"]

    logging.info(
        "Fetching RSS [%s]: %s",
        category_name,
        rss_url,
    )

    stats = {
        "category": category_name,
        "rss_url": rss_url,
        "rss_entries_available": 0,
        "entries_selected": 0,
        "entries_attempted": 0,
        "collected_successfully": 0,
        "mapped": 0,
        "needs_review": 0,
        "rejected": 0,
        "duplicate_skipped": 0,
    }

    collected = []
    rejected = []

    feed = fetch_feed(session, rss_url)

    stats["rss_entries_available"] = len(feed.entries)

    entries = feed.entries[:limit]
    stats["entries_selected"] = len(entries)

    for entry in entries:
        url = entry.get("link", "").strip()
        normalized_url = normalize_url(url)
        title = normalize_text(entry.get("title", ""))

        # Chống trùng giữa các RSS và trong cùng một RSS.
        if normalized_url and normalized_url in seen_urls:
            stats["duplicate_skipped"] += 1

            logging.info(
                "DUPLICATE SKIPPED | %s | %s",
                category_key,
                title,
            )
            continue

        if normalized_url:
            seen_urls.add(normalized_url)

        stats["entries_attempted"] += 1

        try:
            record = parse_article(session, entry)

            # Ghi nhận RSS đã cung cấp bài báo.
            record["rss_category"] = category_key
            record["rss_url"] = rss_url

            collected.append(record)

            stats["collected_successfully"] += 1

            if record["status"] == "MAPPED":
                stats["mapped"] += 1
            else:
                stats["needs_review"] += 1

            logging.info(
                "[%s] %s | %s",
                category_key,
                record["status"],
                record["title"],
            )

        except Exception as exc:
            rejected.append({
                "title": title,
                "url": url,
                "rss_category": category_key,
                "rss_url": rss_url,
                "error": str(exc),
                "collected_at": datetime.now(
                    timezone.utc
                ).isoformat(),
            })

            stats["rejected"] += 1

            logging.warning(
                "[%s] REJECTED | %s | %s",
                category_key,
                title,
                exc,
            )

        time.sleep(max(0, delay))

    return collected, rejected, stats


def main():
    parser = argparse.ArgumentParser(
        description="Collect news articles from VnExpress RSS categories"
    )

    parser.add_argument(
        "--category",
        type=str,
        default="latest",
        choices=["all"] + list(RSS_FEEDS.keys()),
        help=(
            "RSS category to collect. "
            "'all' collects latest and all configured categories."
        ),
    )

    parser.add_argument(
        "--limit-per-category",
        type=int,
        default=20,
        help="Maximum number of articles per RSS feed (default: 20)",
    )

    # Tương thích với lệnh --limit của phiên bản cũ.
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Legacy option. Overrides --limit-per-category "
            "for every selected RSS feed."
        ),
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Delay between article requests in seconds",
    )

    args = parser.parse_args()

    limit = (
        args.limit
        if args.limit is not None
        else args.limit_per_category
    )

    if limit < 1:
        parser.error("Article limit must be at least 1")

    if args.delay < 0:
        parser.error("--delay cannot be negative")

    if args.category == "all":
        selected_feeds = RSS_FEEDS
    else:
        selected_feeds = {
            args.category: RSS_FEEDS[args.category]
        }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update(HEADERS)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_file = (
        OUTPUT_DIR / f"vnexpress_{timestamp}.jsonl"
    )

    all_collected = []
    all_rejected = []
    category_stats = {}

    # Dùng chung giữa tất cả RSS để chống trùng URL.
    seen_urls = set()

    for category_key, feed_config in selected_feeds.items():
        try:
            collected, rejected, stats = collect_from_feed(
                session=session,
                category_key=category_key,
                feed_config=feed_config,
                limit=limit,
                delay=args.delay,
                seen_urls=seen_urls,
            )

            all_collected.extend(collected)
            all_rejected.extend(rejected)

            category_stats[category_key] = stats

        except Exception as exc:
            logging.exception(
                "Cannot process RSS category: %s",
                category_key,
            )

            category_stats[category_key] = {
                "category": feed_config["name"],
                "rss_url": feed_config["url"],
                "rss_entries_available": 0,
                "entries_selected": 0,
                "entries_attempted": 0,
                "collected_successfully": 0,
                "mapped": 0,
                "needs_review": 0,
                "rejected": 0,
                "duplicate_skipped": 0,
                "feed_error": str(exc),
            }

    # Ghi raw JSONL.
    with output_file.open("w", encoding="utf-8") as file:
        for record in all_collected:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    # Ghi rejected JSONL.
    rejected_file = None

    if all_rejected:
        rejected_file = (
            OUTPUT_DIR.parent
            / "rejected"
            / f"vnexpress_rejected_{timestamp}.jsonl"
        )

        rejected_file.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with rejected_file.open(
            "w",
            encoding="utf-8",
        ) as file:
            for record in all_rejected:
                file.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )

    mapped_count = sum(
        record["status"] == "MAPPED"
        for record in all_collected
    )

    review_count = len(all_collected) - mapped_count

    summary = {
        "source": "VnExpress",
        "collection_mode": args.category,
        "limit_per_category": limit,
        "delay_seconds": args.delay,
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "categories_selected": list(selected_feeds.keys()),
        "total_rss_feeds": len(selected_feeds),
        "total_collected": len(all_collected),
        "total_mapped": mapped_count,
        "total_needs_review": review_count,
        "total_rejected": len(all_rejected),
        "total_duplicate_skipped": sum(
            stats.get("duplicate_skipped", 0)
            for stats in category_stats.values()
        ),
        "output_file": str(output_file),
        "rejected_file": (
            str(rejected_file) if rejected_file else None
        ),
        "category_statistics": category_stats,
    }

    manifest_file = (
        OUTPUT_DIR.parent
        / "metadata"
        / f"vnexpress_manifest_{timestamp}.json"
    )

    manifest_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_file.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    logging.info("========== COLLECTION SUMMARY ==========")
    logging.info("Mode: %s", args.category)
    logging.info("RSS feeds: %d", len(selected_feeds))
    logging.info("Collected: %d", len(all_collected))
    logging.info("Mapped: %d", mapped_count)
    logging.info("Needs review: %d", review_count)
    logging.info("Rejected: %d", len(all_rejected))
    logging.info(
        "Duplicate skipped: %d",
        summary["total_duplicate_skipped"],
    )
    logging.info("Output: %s", output_file)
    logging.info("Manifest: %s", manifest_file)


if __name__ == "__main__":
    main()
