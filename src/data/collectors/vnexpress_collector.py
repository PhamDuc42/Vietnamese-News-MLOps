
import argparse
import hashlib
import json
import logging
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


PROJECT_ROOT = Path(__file__).resolve().parents[3]

BASE_DIR = PROJECT_ROOT / "data" / "external" / "vnexpress"
RAW_DIR = BASE_DIR / "raw"
REJECTED_DIR = BASE_DIR / "rejected"
METADATA_DIR = BASE_DIR / "metadata"

OUTPUT_FILE = RAW_DIR / "vnexpress_paginated.jsonl"
REJECTED_FILE = REJECTED_DIR / "vnexpress_paginated_rejected.jsonl"
CHECKPOINT_FILE = METADATA_DIR / "vnexpress_crawl_checkpoint.json"

CATEGORIES = {
    "thoi-su": {
        "name": "Thời sự",
        "slug": "thoi-su",
        "label": "Thời sự",
    },
    "the-gioi": {
        "name": "Thế giới",
        "slug": "the-gioi",
        "label": "Thế giới",
    },
    "kinh-doanh": {
        "name": "Kinh doanh",
        "slug": "kinh-doanh",
        "label": "Kinh doanh",
    },
    "khoa-hoc-cong-nghe": {
        "name": "Khoa học - Công nghệ",
        "slug": "khoa-hoc-cong-nghe",
        "label": "Khoa học - Công nghệ",
    },
    "bat-dong-san": {
        "name": "Bất động sản",
        "slug": "bat-dong-san",
        "label": "Bất động sản",
    },
    "suc-khoe": {
        "name": "Sức khỏe",
        "slug": "suc-khoe",
        "label": "Sức khỏe",
    },
    "the-thao": {
        "name": "Thể thao",
        "slug": "the-thao",
        "label": "Thể thao",
    },
    "giai-tri": {
        "name": "Giải trí",
        "slug": "giai-tri",
        "label": "Giải trí",
    },
    "phap-luat": {
        "name": "Pháp luật",
        "slug": "phap-luat",
        "label": "Pháp luật",
    },
    "giao-duc": {
        "name": "Giáo dục",
        "slug": "giao-duc",
        "label": "Giáo dục",
    },
    "doi-song": {
        "name": "Đời sống",
        "slug": "doi-song",
        "label": "Đời sống",
    },
}

LABELS = {
    "thoi su": "Thời sự",
    "the gioi": "Thế giới",
    "kinh doanh": "Kinh doanh",
    "khoa hoc cong nghe": "Khoa học - Công nghệ",
    "bat dong san": "Bất động sản",
    "suc khoe": "Sức khỏe",
    "the thao": "Thể thao",
    "giai tri": "Giải trí",
    "phap luat": "Pháp luật",
    "giao duc": "Giáo dục",
    "doi song": "Đời sống",
    "gia dinh": "Đời sống",
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,"
        "application/xml;q=0.9,image/avif,*/*;q=0.8"
    ),
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8",
    "Referer": "https://vnexpress.net/",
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


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def normalize_text(value):
    if not value:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def remove_accents(value):
    value = unicodedata.normalize("NFD", value)
    value = "".join(
        char for char in value
        if unicodedata.category(char) != "Mn"
    )
    return value.replace("đ", "d").replace("Đ", "D")


def normalize_category(value):
    if not value:
        return None

    key = remove_accents(
        normalize_text(value).casefold()
    )

    key = re.sub(r"[-_]+", " ", key)
    key = re.sub(r"\s+", " ", key).strip()

    return LABELS.get(key)


def normalize_url(url):
    if not url:
        return ""

    parsed = urlparse(url.strip())
    hostname = (parsed.hostname or "").lower()

    if hostname not in {"vnexpress.net", "www.vnexpress.net"}:
        return ""

    path = parsed.path.rstrip("/")

    return urlunparse((
        "https",
        "vnexpress.net",
        path,
        "",
        "",
        "",
    ))


def calculate_text_hash(text):
    normalized = normalize_text(text).casefold()
    normalized = remove_accents(normalized)

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()



def create_session():
    session = requests.Session()
    session.headers.update(HEADERS)

    retry = Retry(
        total=3,
        connect=3,
        read=2,
        status=3,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=True,
        respect_retry_after_header=True,
    )

    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=10,
        pool_maxsize=10,
    )

    session.mount("https://", adapter)
    session.mount("http://", adapter)

    return session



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

    objects = get_jsonld_objects(soup)

    for obj in objects:
        obj_type = obj.get("@type", [])

        if isinstance(obj_type, str):
            obj_type = [obj_type]

        if "NewsArticle" in obj_type or "Article" in obj_type:
            article_data = obj
            break

    for obj in objects:
        obj_type = obj.get("@type", [])

        if isinstance(obj_type, str):
            obj_type = [obj_type]

        if "BreadcrumbList" not in obj_type:
            continue

        names = []

        for element in obj.get("itemListElement", []):
            if not isinstance(element, dict):
                continue

            item = element.get("item", {})
            name = element.get("name")

            if not name and isinstance(item, dict):
                name = item.get("name")

            if name:
                names.append(normalize_text(name))

        if names:
            breadcrumb_names = names
            break

    article_sections = []

    if article_data:
        sections = article_data.get("articleSection", [])

        if isinstance(sections, str):
            sections = [sections]

        article_sections = [
            normalize_text(section)
            for section in sections
            if normalize_text(section)
        ]

    # Không ghi đè articleSection bằng breadcrumb một cách mặc định.
    # Việc xác định nhãn sẽ được thực hiện riêng ở bước mapping.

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
        "source_category": (
            article_sections[0] if article_sections else None
        ),
        "article_sections": article_sections,
        "breadcrumbs": breadcrumb_names,
        "author": normalize_text(author) if author else None,
        "published_at": published_at,
        "headline": (
            article_data.get("headline")
            if article_data else None
        ),
        "description": (
            article_data.get("description")
            if article_data else None
        ),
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
            style=re.compile(r"display\s*:\s*none", re.I)
        )

        if hidden_parent:
            continue

        text = normalize_text(
            paragraph.get_text(" ", strip=True)
        )

        if not text or is_caption(text):
            continue

        style = (paragraph.get("style") or "").lower()

        if (
            "text-align:right" in style
            or "text-align: right" in style
        ) and len(text) <= 100:
            continue

        # Loại các đoạn điều hướng hoặc lời kêu gọi tương tác.
        noise_patterns = [
            r"^xem thêm$",
            r"^đọc tiếp$",
            r"^chia sẻ$",
            r"^bình luận$",
            r"^theo dõi vnexpress$",
        ]

        if any(
            re.search(pattern, text, re.I)
            for pattern in noise_patterns
        ):
            continue

        fingerprint = calculate_text_hash(text)

        if fingerprint in seen:
            continue

        seen.add(fingerprint)
        paragraphs.append(text)

    if not paragraphs:
        return None

    content = "\n".join(paragraphs)

    # Bài quá ngắn thường là lỗi trích xuất hoặc nội dung không đầy đủ.
    if len(content) < 200:
        return None

    return content



def extract_article_links(soup, page_url):
    links = {}

    for anchor in soup.find_all("a", href=True):
        absolute_url = urljoin(page_url, anchor["href"])
        normalized = normalize_url(absolute_url)

        if not normalized:
            continue

        if not urlparse(normalized).path.endswith(".html"):
            continue

        title = normalize_text(anchor.get_text(" ", strip=True))

        links[normalized] = title

    return links


def build_page_url(slug, page_number):
    if page_number <= 1:
        return f"https://vnexpress.net/{slug}"

    return f"https://vnexpress.net/{slug}-p{page_number}"


def fetch_listing_page(session, url, timeout):
    response = session.get(url, timeout=timeout)
    response.raise_for_status()

    soup = BeautifulSoup(response.content, "lxml")
    return soup


def parse_article(session, url, listing_category, timeout):
    response = session.get(url, timeout=timeout)
    response.raise_for_status()

    soup = BeautifulSoup(response.content, "lxml")

    metadata = extract_metadata(soup)
    content = extract_article_text(soup)

    if not content:
        raise ValueError("Cannot extract article body")

    title = (
        normalize_text(metadata.get("headline"))
        or normalize_text(
            soup.find("h1").get_text(" ", strip=True)
            if soup.find("h1") else ""
        )
    )

    if not title and soup.title:
        title = normalize_text(
            soup.title.get_text(" ", strip=True)
        )

    if not title:
        raise ValueError("Article has no title")

    # Ưu tiên articleSection từ JSON-LD.
    mapped_label = normalize_category(
        metadata.get("source_category")
    )
    label_source = None

    if mapped_label:
        label_source = "article_section"

    # Nếu không nhận diện được, thử từng breadcrumb.
    if not mapped_label:
        for breadcrumb in reversed(
            metadata.get("breadcrumbs", [])
        ):
            candidate_label = normalize_category(breadcrumb)

            if candidate_label:
                mapped_label = candidate_label
                label_source = "breadcrumb"
                break

    # Cuối cùng mới sử dụng danh mục trang đang thu thập.
    if not mapped_label:
        mapped_label = listing_category
        label_source = "listing_fallback"

    description = normalize_text(
        metadata.get("description") or ""
    )

    text_hash = calculate_text_hash(content)

    return {
        "title": title,
        "text": content,
        "description": description,
        "source": "VnExpress",
        "source_category": (
            metadata.get("source_category")
            or listing_category
        ),
        "mapped_label": mapped_label,
        "label_source": label_source,
        "status": (
            "MAPPED" if mapped_label else "NEEDS_REVIEW"
        ),
        "url": url,
        "text_hash": text_hash,
        "published_at": metadata.get("published_at"),
        "author": metadata.get("author"),
        "breadcrumbs": metadata.get("breadcrumbs", []),
        "collected_at": utc_now(),
    }


def append_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )


def read_jsonl_records(path):
    if not path.exists():
        return

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            try:
                record = json.loads(line)
                if isinstance(record, dict):
                    yield record
            except json.JSONDecodeError:
                continue


def load_existing_state():
    processed_urls = set()
    collected_urls = set()
    text_hashes = set()

    # Đọc toàn bộ dữ liệu raw cũ để không thu thập lại.
    for path in RAW_DIR.glob("*.jsonl"):
        for record in read_jsonl_records(path):
            url = normalize_url(record.get("url", ""))

            if url:
                processed_urls.add(url)
                collected_urls.add(url)

            text = record.get("text", "")
            if text:
                text_hashes.add(
                    record.get("text_hash")
                    or calculate_text_hash(text)
                )
    # Đọc rejected cũ để không thử lại liên tục các URL lỗi.
    # Chỉ bỏ qua URL có lỗi cố định.
    retryable_errors = (
        "timeout",
        "connection",
        "429",
        "500",
        "502",
        "503",
        "504",
        "temporarily unavailable",
        "remote end closed",
    )

    permanent_errors = (
        "404",
        "410",
        "cannot extract article body",
        "article has no title",
    )

    for path in REJECTED_DIR.glob("*.jsonl"):
        for record in read_jsonl_records(path):
            url = normalize_url(record.get("url", ""))

            if not url:
                continue

            error = str(record.get("error", "")).lower()

            if any(item in error for item in retryable_errors):
                continue

            if any(item in error for item in permanent_errors):
                processed_urls.add(url)
                continue

        # Lỗi không xác định: cho phép thử lại.
            continue

    # Đọc các bản validated nếu có.
    processed_dir = BASE_DIR / "processed"

    if processed_dir.exists():
        for path in processed_dir.glob("vnexpress_validated_*.jsonl"):
            for record in read_jsonl_records(path):
                url = normalize_url(record.get("url", ""))
                if url:
                    processed_urls.add(url)
                    collected_urls.add(url)

                text = record.get("text", "")
                if text:
                    text_hashes.add(calculate_text_hash(text))

    return processed_urls, collected_urls, text_hashes



def load_checkpoint():
    default_checkpoint = {
        "next_page": {
            key: 1 for key in CATEGORIES
        }
    }

    if not CHECKPOINT_FILE.exists():
        return default_checkpoint

    try:
        data = json.loads(
            CHECKPOINT_FILE.read_text(encoding="utf-8")
        )

        if not isinstance(data, dict):
            raise ValueError("Invalid checkpoint structure")

        next_page = data.get("next_page")

        if not isinstance(next_page, dict):
            raise ValueError("Invalid next_page structure")

        for key in CATEGORIES:
            value = next_page.get(key, 1)

            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 1
            ):
                value = 1

            next_page[key] = value

        data["next_page"] = next_page
        return data

    except (json.JSONDecodeError, OSError, ValueError):
        logging.warning(
            "Checkpoint invalid; starting at page 1"
        )
        return default_checkpoint


def save_checkpoint(checkpoint):
    CHECKPOINT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint["updated_at"] = utc_now()

    temp_file = CHECKPOINT_FILE.with_suffix(".tmp")

    temp_file.write_text(
        json.dumps(
            checkpoint,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    temp_file.replace(CHECKPOINT_FILE)
def collect(args):
    started_at = utc_now()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    DAILY_DIR = RAW_DIR / "daily"
    DAILY_DIR.mkdir(parents=True, exist_ok=True)

    DAILY_OUTPUT_FILE = (
        DAILY_DIR / f"vnexpress_daily_{timestamp}.jsonl"
    )

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    REJECTED_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    session = create_session()

    processed_urls, collected_urls, text_hashes = (
        load_existing_state()
    )

    checkpoint = load_checkpoint()

    initial_count = len(collected_urls)
    new_count = 0

    stats = {
        key: {
            "pages_scanned": 0,
            "article_links_found": 0,
            "new_articles_collected": 0,
            "duplicate_url_skipped": 0,
            "duplicate_text_skipped": 0,
            "rejected": 0,
            "listing_errors": 0,
        }
        for key in CATEGORIES
    }

    logging.info("Existing unique collected articles: %d", initial_count)
    logging.info("Target cumulative articles: %d", args.target)

    for category_key, config in CATEGORIES.items():
        if len(collected_urls) >= args.target:
            break

        category_label = config["label"]
        slug = config["slug"]

        page = checkpoint["next_page"].get(category_key, 1)
        pages_this_run = 0

        logging.info(
            "Starting category: %s | Next page: %d",
            category_label,
            page,
        )

        while pages_this_run < args.max_pages_per_category:
            if len(collected_urls) >= args.target:
                break

            if (
                args.max_new_articles > 0
                and new_count >= args.max_new_articles
            ):
                break

            page_url = build_page_url(slug, page)

            try:
                soup = fetch_listing_page(
                    session,
                    page_url,
                    args.timeout,
                )

                links = extract_article_links(soup, page_url)

            except Exception as exc:
                stats[category_key]["listing_errors"] += 1

                logging.error(
                    "Listing page failed: %s | %s",
                    page_url,
                    exc,
                )

                # Không tăng page để lần sau có thể thử lại.
                break

            if not links:
                logging.info(
                    "No article links on %s; stopping category",
                    page_url,
                )
                break

            stats[category_key]["pages_scanned"] += 1
            stats[category_key]["article_links_found"] += len(links)

            logging.info(
                "PAGE %s | %d article links",
                page_url,
                len(links),
            )

            for url, listing_title in links.items():
                if len(collected_urls) >= args.target:
                    break

                if (
                    args.max_new_articles > 0
                    and new_count >= args.max_new_articles
                ):
                    break

                if url in processed_urls:
                    stats[category_key]["duplicate_url_skipped"] += 1
                    continue

                try:
                    record = parse_article(
                        session,
                        url,
                        category_label,
                        args.timeout,
                    )

                    if not record["text"].strip():
                        raise ValueError("Empty article text")

                    if record["text_hash"] in text_hashes:
                        stats[category_key]["duplicate_text_skipped"] += 1
                        processed_urls.add(url)
                        continue

                    record["listing_category"] = category_key
                    record["listing_page"] = page_url

                    # Kho dữ liệu thô tích lũy
                    append_jsonl(OUTPUT_FILE, record)

                    # Dữ liệu riêng của lần thu thập hiện tại
                    append_jsonl(DAILY_OUTPUT_FILE, record)

                    processed_urls.add(url)
                    collected_urls.add(url)
                    text_hashes.add(record["text_hash"])

                    new_count += 1

                    stats[category_key]["new_articles_collected"] += 1

                    logging.info(
                        "[%s] %d/%d | %s",
                        category_label,
                        len(collected_urls),
                        args.target,
                        record["title"],
                    )

                except Exception as exc:
                    rejected_record = {
                        "title": listing_title,
                        "url": url,
                        "listing_category": category_key,
                        "listing_page": page_url,
                        "error": str(exc),
                        "collected_at": utc_now(),
                    }

                    append_jsonl(
                        REJECTED_FILE,
                        rejected_record,
                    )

                    processed_urls.add(url)
                    stats[category_key]["rejected"] += 1

                    logging.warning(
                        "REJECTED | %s | %s",
                        listing_title,
                        exc,
                    )

                time.sleep(args.delay)

            # Chỉ đánh dấu trang hoàn tất sau khi đã xử lý xong.
            # Nếu bị dừng giữa trang, các URL đã lưu sẽ được bỏ qua
            # khi chạy lại nhờ load_existing_state().
            page += 1
            pages_this_run += 1

            checkpoint["next_page"][category_key] = page
            save_checkpoint(checkpoint)

            time.sleep(args.page_delay)

            if (
                args.max_new_articles > 0
                and new_count >= args.max_new_articles
            ):
                break

        save_checkpoint(checkpoint)

        logging.info(
            "Finished category: %s | Next page: %d",
            category_label,
            checkpoint["next_page"][category_key],
        )
    session.close()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report = {
        "source": "VnExpress",
        "collection_mode": "paginated_category_crawl",
        "started_at": started_at,
        "completed_at": utc_now(),
        "target_cumulative_articles": args.target,
        "initial_unique_articles": initial_count,
        "new_articles_collected": new_count,
        "final_unique_articles": len(collected_urls),
        "remaining_to_target": max(
            0,
            args.target - len(collected_urls),
        ),
        "max_pages_per_category": args.max_pages_per_category,
        "article_delay_seconds": args.delay,
        "page_delay_seconds": args.page_delay,
        "output_file": str(OUTPUT_FILE),
        "daily_output_file": str(DAILY_OUTPUT_FILE),
        "rejected_file": str(REJECTED_FILE),
        "checkpoint_file": str(CHECKPOINT_FILE),
        "category_statistics": stats,
    }

    report_file = (
        METADATA_DIR
        / f"vnexpress_paginated_manifest_{timestamp}.json"
    )

    report_file.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    logging.info("=" * 60)
    logging.info("COLLECTION SUMMARY")
    logging.info("Initial unique articles: %d", initial_count)
    logging.info("New articles: %d", new_count)
    logging.info("Final unique articles: %d", len(collected_urls))
    logging.info("Target: %d", args.target)
    logging.info(
        "Remaining: %d",
        max(0, args.target - len(collected_urls)),
    )
    logging.info("Output: %s", OUTPUT_FILE)
    logging.info("Checkpoint: %s", CHECKPOINT_FILE)
    logging.info("Manifest: %s", report_file)


def main():
    parser = argparse.ArgumentParser(
        description="Paginated VnExpress article collector"
    )

    parser.add_argument(
        "--target",
        type=int,
        default=20000,
        help="Target cumulative number of unique articles",
    )

    parser.add_argument(
        "--max-pages-per-category",
        type=int,
        default=10,
        help="Maximum pages per category in one run",
    )

    parser.add_argument(
        "--max-new-articles",
        type=int,
        default=0,
        help="Maximum new articles in one run; 0 means unlimited",
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=1.5,
        help="Delay between article requests",
    )

    parser.add_argument(
        "--page-delay",
        type=float,
        default=2.0,
        help="Delay between listing pages",
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="HTTP request timeout in seconds",
    )

    args = parser.parse_args()

    if args.target < 1:
        parser.error("--target must be positive")

    if args.max_pages_per_category < 1:
        parser.error("--max-pages-per-category must be positive")

    if args.max_new_articles < 0:
        parser.error("--max-new-articles cannot be negative")

    if args.delay < 0 or args.page_delay < 0:
        parser.error("Delays cannot be negative")

    collect(args)


if __name__ == "__main__":
    main()
