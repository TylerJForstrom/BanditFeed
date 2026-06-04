"""Synthetic item catalog generator.

Each item has:
    id, title, snippet, source, topic_vector (8 dims, sums to 1),
    length_bucket, length_idx, recency_idx, feature_vector

The feature vector (`topic_vector` + length_idx + recency_idx, total 10 dims)
is the `x` that the contextual bandit consumes.

This is procedural so the demo runs without external data. Swap for a real
ingestion pipeline (HN / arXiv / RSS) by writing items in the same JSON shape.
"""

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from typing import List, Optional
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

import numpy as np


TOPICS = [
    "tech", "science", "business", "sports",
    "entertainment", "politics", "lifestyle", "education",
]
LENGTH_BUCKETS = ["short", "medium", "long"]
LENGTH_IDX = {"short": 0.0, "medium": 0.5, "long": 1.0}
SOURCES = [
    "Hacker News", "arXiv", "GitHub Trending", "Substack",
    "Wired", "The Economist", "Quanta", "MIT Tech Review",
]

VARIANT_PREFIXES = [
    "Briefing",
    "Deep dive",
    "Field report",
    "Case study",
    "Trend watch",
    "Playbook",
]

# 10 titles per topic, kept generic so they look like real headlines
TITLE_POOL = {
    "tech": [
        "Why Rust is quietly taking over systems programming",
        "How a small team shipped a database in 12 weeks",
        "The case against microservices for early-stage startups",
        "Building a vector search engine from scratch",
        "What we learned running Postgres at petabyte scale",
        "A new compiler pass that speeds up Python by 40%",
        "The architecture behind a real-time collaboration tool",
        "Why CRDTs are finally ready for production",
        "An honest review of three GPU rental providers",
        "What I changed after my third incident in a month",
    ],
    "science": [
        "A new technique for imaging single molecules in motion",
        "Why mitochondrial DNA might rewrite human migration history",
        "Quantum error correction crosses an important threshold",
        "How a forgotten 1960s experiment is back in the spotlight",
        "Climate models are converging on a narrower sensitivity range",
        "A simpler proof of the Collatz conjecture (almost)",
        "Why CRISPR-based diagnostics are leaving the lab",
        "An unexpected link between sleep and immune memory",
        "Direct fusion energy: where the latest results actually land",
        "New evidence for an ocean beneath Europa's ice",
    ],
    "business": [
        "Why the unit economics of food delivery still don't work",
        "Inside the quiet pivot of a once-hyped fintech",
        "The bond market is telling a different story than the Fed",
        "How a 30-person team beat incumbents in legal tech",
        "The end of zero-interest-rate engineering culture",
        "What private credit looks like when rates are real",
        "A founder's playbook for negotiating a down round",
        "Why pricing pages are getting longer (and what to do about it)",
        "The case for hiring a CFO before a VP of sales",
        "How one company turned a tariff into a moat",
    ],
    "sports": [
        "What an NBA front office actually does in the offseason",
        "How analytics finally cracked the NFL run game",
        "A coach's notebook from a championship-winning season",
        "Why the marathon world record keeps falling",
        "The unsung work of an MLB advance scout",
        "How tennis is quietly becoming a data sport",
        "A junior hockey player's path to the draft",
        "Why the Premier League is becoming harder to predict",
        "What heart rate variability tells endurance athletes",
        "The economics of a college football conference realignment",
    ],
    "entertainment": [
        "Why the prestige TV bubble may finally be deflating",
        "An oral history of a cult-classic indie film",
        "How a small label discovered three breakout artists this year",
        "The streaming wars are over. Now what?",
        "Why concert ticket prices broke the secondary market",
        "Inside a writers' room when the strike ended",
        "What a sketch comedy boom looks like in 2026",
        "The slow comeback of physical media",
        "How a video game studio survived a publisher pulling out",
        "Why this season's best show won't get a second season",
    ],
    "politics": [
        "What the latest redistricting fight is really about",
        "How a small caucus reshaped a major spending bill",
        "Inside a quiet bipartisan effort on AI policy",
        "The shifting electoral map in the Sun Belt",
        "Why local elections suddenly matter to national donors",
        "A field report from a closely-watched primary",
        "How a court decision moved markets and ballots",
        "What pollsters are doing differently this cycle",
        "Why coalition politics is back in unexpected places",
        "A long-time staffer on what changed after the last election",
    ],
    "lifestyle": [
        "A weekend in a city that rewards walking",
        "Why home espresso is having a renaissance",
        "What chefs cook at home when they're tired",
        "A practical guide to better sleep that actually works",
        "Why one-bag travel is more than a trend",
        "How a small kitchen renovation paid for itself",
        "The case for boring exercise routines",
        "A dinner party menu you can prep in an hour",
        "Why everyone is suddenly fermenting things again",
        "The right way to break in a new pair of boots",
    ],
    "education": [
        "Why active recall beats rereading, and by how much",
        "What an experienced tutor noticed about online learners",
        "The quiet rise of vocational programs in liberal arts colleges",
        "How a high school cut its dropout rate in half",
        "Why graduate stipends are finally getting raises",
        "An honest look at how AI is changing student writing",
        "What a longitudinal study found about early reading",
        "The math curriculum debate, explained without jargon",
        "How a community college became a transfer powerhouse",
        "Why some PhD programs are shrinking on purpose",
    ],
}


@dataclass
class Item:
    id: int
    title: str
    snippet: str
    source: str
    url: str
    image_url: str
    dominant_topic: str
    topic_vector: List[float]
    length_bucket: str
    length_idx: float
    recency_idx: float
    feature_vector: List[float]


def _topic_vector(dominant: str, rng: np.random.Generator) -> List[float]:
    """Soft topic vector: large mass on the dominant topic, smaller on a few others."""
    base = np.full(len(TOPICS), 0.02)
    base[TOPICS.index(dominant)] = rng.uniform(0.65, 0.85)
    # Sprinkle small mass on 1-2 random secondary topics
    n_secondary = int(rng.integers(1, 3))
    others = [i for i in range(len(TOPICS)) if TOPICS[i] != dominant]
    chosen = rng.choice(others, size=n_secondary, replace=False)
    for idx in chosen:
        base[idx] += rng.uniform(0.05, 0.15)
    return (base / base.sum()).tolist()


def _base_title(title: str) -> str:
    for prefix in VARIANT_PREFIXES:
        marker = f"{prefix}: "
        if title.startswith(marker):
            return title[len(marker):]
    return title


def _snippet(topic: str, title: str) -> str:
    subject = _base_title(title).split(":")[0].strip().rstrip(".")
    return (
        f"{subject}. "
        f"A piece on {topic} with practical takeaways and a clear point of view."
    )


def _strip_html(value: str) -> str:
    text = re.sub(r"<[^>]+>", " ", value or "")
    text = unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _first_text(node: ET.Element, names: List[str]) -> str:
    wanted = {name.lower() for name in names}
    for child in node.iter():
        if _local_name(child.tag) in wanted and child.text:
            return _strip_html(child.text)
    return ""


def _first_attr(node: ET.Element, names: List[str], attr: str) -> str:
    wanted = {name.lower() for name in names}
    for child in node.iter():
        if _local_name(child.tag) in wanted and attr in child.attrib:
            return child.attrib[attr].strip()
    return ""


def _first_link(node: ET.Element) -> str:
    for child in node:
        if _local_name(child.tag) != "link":
            continue
        href = child.attrib.get("href")
        if href:
            rel = child.attrib.get("rel", "alternate").lower()
            if rel in {"alternate", ""}:
                return href.strip()
        if child.text:
            return child.text.strip()
    return _first_text(node, ["link"])


def _source_from_url(url: str, fallback: str) -> str:
    host = urlparse(url).netloc.replace("www.", "")
    if not host:
        return fallback
    name = host.split(".")[0].replace("-", " ")
    return name.title()


def _length_bucket(title: str, snippet: str) -> str:
    n_words = len((title + " " + snippet).split())
    if n_words < 28:
        return "short"
    if n_words < 58:
        return "medium"
    return "long"


def _recency_idx(published: str, fallback: float) -> float:
    if not published:
        return fallback
    candidates = [
        "%a, %d %b %Y %H:%M:%S %z",
        "%a, %d %b %Y %H:%M:%S %Z",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d",
    ]
    cleaned = published.strip().replace("GMT", "+0000")
    for fmt in candidates:
        try:
            dt = datetime.strptime(cleaned, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            age_days = max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 86400)
            return float(max(0.2, min(1.0, 1.0 - age_days / 45.0)))
        except ValueError:
            continue
    return fallback


def _looks_like_promo(title: str) -> bool:
    banned = [
        "coupon",
        "coupons",
        "promo code",
        "deal:",
        "deals:",
        "% off",
        "discount",
    ]
    lowered = title.casefold()
    return any(term in lowered for term in banned)


def fetch_feed_items(feed: dict, timeout: int = 20) -> List[dict]:
    req = Request(
        feed["url"],
        headers={"User-Agent": "BanditFeed demo article fetcher/1.0"},
    )
    with urlopen(req, timeout=timeout) as response:
        raw = response.read()
    root = ET.fromstring(raw)
    nodes = [node for node in root.iter() if _local_name(node.tag) in {"item", "entry"}]
    items = []
    for node in nodes:
        title = _first_text(node, ["title"])
        url = _first_link(node)
        if not title or not url:
            continue
        if _looks_like_promo(title):
            continue
        snippet = _first_text(node, ["description", "summary", "content", "encoded"])
        snippet = snippet or f"Real article from {feed.get('source', 'RSS')}."
        image_url = (
            _first_attr(node, ["content", "thumbnail"], "url")
            or _first_attr(node, ["enclosure"], "url")
        )
        published = _first_text(node, ["pubDate", "published", "updated"])
        items.append({
            "title": title,
            "snippet": snippet,
            "source": feed.get("source") or _source_from_url(url, "RSS"),
            "url": url,
            "image_url": image_url,
            "dominant_topic": feed["topic"],
            "published": published,
        })
    return items


def generate_real_items(feeds: List[dict], n_items: Optional[int] = None,
                        seed: int = 0) -> List[Item]:
    rng = np.random.default_rng(int(seed))
    rows: List[dict] = []
    seen_urls = set()
    seen_titles = set()
    for feed in feeds:
        try:
            fetched = fetch_feed_items(feed)
        except Exception as exc:
            print(f"Skipping {feed.get('source', feed.get('url'))}: {exc}")
            continue
        for row in fetched:
            key_url = row["url"].split("?", 1)[0]
            key_title = row["title"].casefold()
            if key_url in seen_urls or key_title in seen_titles:
                continue
            seen_urls.add(key_url)
            seen_titles.add(key_title)
            rows.append(row)
    rng.shuffle(rows)
    if n_items is not None:
        rows = rows[:int(n_items)]

    items: List[Item] = []
    for i, row in enumerate(rows):
        topic = row["dominant_topic"]
        length_bucket = _length_bucket(row["title"], row["snippet"])
        length_idx = LENGTH_IDX[length_bucket]
        recency_idx = _recency_idx(row.get("published", ""), float(rng.uniform(0.35, 0.95)))
        topic_vec = _topic_vector(topic, rng)
        feature_vec = topic_vec + [length_idx, recency_idx]
        items.append(Item(
            id=i,
            title=row["title"],
            snippet=row["snippet"],
            source=row["source"],
            url=row["url"],
            image_url=row.get("image_url", ""),
            dominant_topic=topic,
            topic_vector=topic_vec,
            length_bucket=length_bucket,
            length_idx=length_idx,
            recency_idx=recency_idx,
            feature_vector=feature_vec,
        ))
    return items


def generate_items(n_items: int = 80, seed: int = 0) -> List[Item]:
    rng = np.random.default_rng(int(seed))
    items: List[Item] = []
    # Round-robin across topics so the catalog is balanced
    flat_titles = [(t, title) for t in TOPICS for title in TITLE_POOL[t]]
    rng.shuffle(flat_titles)
    base_count = len(flat_titles)
    if n_items > base_count:
        # Cycle through if requested more than available
        flat_titles = flat_titles * (n_items // base_count + 1)
    for i in range(int(n_items)):
        topic, title = flat_titles[i]
        cycle = i // base_count
        if cycle:
            prefix = VARIANT_PREFIXES[(cycle - 1) % len(VARIANT_PREFIXES)]
            title = f"{prefix}: {title}"
        length_bucket = LENGTH_BUCKETS[int(rng.integers(0, len(LENGTH_BUCKETS)))]
        length_idx = LENGTH_IDX[length_bucket]
        recency_idx = float(rng.uniform(0.2, 1.0))
        topic_vec = _topic_vector(topic, rng)
        feature_vec = topic_vec + [length_idx, recency_idx]
        items.append(Item(
            id=i,
            title=title,
            snippet=_snippet(topic, title),
            source=SOURCES[int(rng.integers(0, len(SOURCES)))],
            url="",
            image_url="",
            dominant_topic=topic,
            topic_vector=topic_vec,
            length_bucket=length_bucket,
            length_idx=length_idx,
            recency_idx=recency_idx,
            feature_vector=feature_vec,
        ))
    return items


def feature_dim() -> int:
    return len(TOPICS) + 2  # topic dims + length + recency


def write_items(items: List[Item], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "topics": TOPICS,
        "length_buckets": LENGTH_BUCKETS,
        "sources": SOURCES,
        "feature_dim": feature_dim(),
        "items": [asdict(it) for it in items],
    }
    with open(p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_items(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
