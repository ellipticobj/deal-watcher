from urllib.parse import quote, urlencode, urljoin, urlsplit, urlunsplit
from curl_cffi import requests as cffi_requests
from bs4 import BeautifulSoup

import re
import json


SKIP_BADGES = {"spotlight", "promoted", "bumped"}
BASE_URL = "https://carousell.sg"

CONDITION_WORDS = {
    "brand new",
    "like new",
    "lightly used",
    "well used",
    "heavily used",
    "new",
    "used",
}

SKIP_TITLE_TEXTS = CONDITION_WORDS | {
    "buyer protection",
    "instantbuy",
    "instant buy",
    "free shipping",
    "free delivery",
    "protected",
    "deals",
    "free",
    "bump",
    "bumped",
    "spotlight",
    "promoted",
    "fast deal",
    "reserved",
    "sold",
    "meet-up",
    "meetup",
    "delivery",
    "mailing",
}


def build_search_url(
    keyword: str,
    min_price: float | None = None,
    max_price: float | None = None,
    condition: str | None = None,
) -> str:
    """adds filters to a carousell search"""
    params = {"sort_by": "3"}  # 3 = most recent

    if min_price is not None:
        params["price_start"] = str(int(min_price))

    if max_price is not None:
        params["price_end"] = str(int(max_price))

    if condition in ("NEW", "USED"):
        params["condition_v2"] = condition

    return f"{BASE_URL}/search/{quote(keyword, safe='')}?{urlencode(params)}"


def clean_url(href: str):
    full = urljoin(BASE_URL, href)
    parts = urlsplit(full)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def is_junk_title(text: str) -> bool:
    t = text.strip()
    low = t.lower()

    if not t or low in SKIP_TITLE_TEXTS:
        return True

    if re.fullmatch(r"S?\$\s*[\d,.]+", t):
        return True

    if re.search(r"\b(ago|min|hr|hour|day|month|year)s?\b", low) and len(t) < 18:
        return True

    if len(re.findall(r"[a-z0-9]", low)) < 3:
        return True

    return False


def extract_slug_title(url: str) -> str:
    path = urlsplit(url).path.strip("/")

    if not path.startswith("p/"):
        return ""

    slug = path[2:]
    slug = re.sub(r"-\d+$", "", slug)
    slug = slug.replace("-", " ")
    slug = re.sub(r"\s+", " ", slug).strip()

    return slug


def parse_price(texts: list[str]) -> float | None:
    for text in texts:
        m = re.search(r"S\$\s*([\d,]+(?:\.\d{1,2})?)", text)

        if m:
            return float(m.group(1).replace(",", ""))

    for text in texts:
        if text.strip().lower() == "free":
            return 0.0

        m = re.search(r"\$\s*([\d,]+(?:\.\d{1,2})?)", text)

        if m:
            return float(m.group(1).replace(",", ""))

    return None


def fetch_description(url: str) -> str:
    try:
        resp = cffi_requests.get(url, impersonate="chrome", timeout=30)
    except Exception as e:
        print(f"Description fetch failed for {url}: {e}")
        return ""

    body = resp.text or ""
    if resp.status_code != 200 or "Just a moment..." in body[:2000]:
        return ""

    soup = BeautifulSoup(body, "html.parser")

    for script in soup.find_all("script", type="application/ld+json"):
        raw = script.string or script.get_text() or ""

        if '"description"' not in raw:
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue

        items = data if isinstance(data, list) else [data]

        for i in items:
            if isinstance(i, dict) and i.get("description"):
                return re.sub(r"\s+", " ", str(i["description"])).strip()

    for selector in ('meta[name="description"]', 'meta[property="og:description"]'):
        tag = soup.select_one(selector)
        if tag and tag.get("content"):
            return re.sub(r"\s+", " ", tag["content"]).strip()

    return ""


def fetch_listings(
    keyword: str,
    min_price: float | None = None,
    max_price: float | None = None,
    condition: str | None = None,
) -> tuple[list[dict], bool]:
    """
    keyword: str of search terms
    min_price: float of min price
    max_price: float of max price

    returns:
    listing: {
        'id': str of listing id,
        'title': str,
        'slug_text': str,
        'price': float of price,
        'url': str,
        'image_url': str,
        'snippet': str of listing snippet,
        'description': str of listing descripion,
        'matches': {
            bool, str of reason
        }
    }
    """
    url = build_search_url(keyword, min_price, max_price, condition)

    try:
        resp = cffi_requests.get(url, impersonate="chrome", timeout=30)
    except Exception as e:
        print(f"Fetch error for {keyword}: {e}")
        return [], False

    body = resp.text or ""

    if resp.status_code in (403, 429, 503) or "Just a moment..." in body[:2000]:
        print(f"Blocked/challenge (HTTP {resp.status_code}) for {keyword}")
        return [], True

    if resp.status_code != 200:
        print(f"HTTP {resp.status_code} for {keyword}")
        return [], False

    soup = BeautifulSoup(body, "html.parser")
    cards = soup.select('[data-testid^="listing-card-"]')
    results = []
    seen_ids = set()

    for card in cards:  # add each listing to results
        testid = card.get("data-testid", "")
        id_match = re.search(r"listing-card-(\d+)", testid)

        if not id_match:
            continue

        listing_id = id_match.group(1)

        if listing_id in seen_ids:
            continue

        seen_ids.add(listing_id)

        # skip spotlight, bumped, promoted listings
        leaf_texts = [t.strip() for t in card.find_all(string=True) if t.strip()]
        leaf_lower = {t.lower() for t in leaf_texts}
        if leaf_lower & SKIP_BADGES:
            continue

        link_tag = card.select_one('a[href*="/p/"]')
        if not link_tag or not link_tag.get("href"):
            continue
        listing_url = clean_url(link_tag["href"])
        slug_text = extract_slug_title(listing_url)
        price = parse_price(leaf_texts)

        # ----- find title -----
        title = ""

        for p in card.find_all("p"):  # try to get listing title
            if p.get("data-testid") == "listing-card-text-seller-name":
                continue

            txt = p.get_text(" ", strip=True)
            if is_junk_title(txt):
                continue
            title = txt
            break

        if not title:  # try to get listing title from image alt text
            for img in card.find_all("img"):
                alt = (img.get("alt") or "").strip()

                if "avatar" in alt.lower() or is_junk_title(alt):
                    continue

                title = alt

                break

        if not title:  # use slug text as listing title, if not just use id
            title = slug_text or f"Carousell listing {listing_id}"

        # ----- find image -----

        image_url = ""

        for img in card.find_all("img"):
            src = (img.get("src") or "").strip()

            if src.startswith("http") and "avatar" not in src.lower():
                image_url = src
                break

        clean_snippet_parts = [
            t for t in leaf_texts if t.lower() not in SKIP_TITLE_TEXTS
        ]

        # ----- find description -----

        description = fetch_description(listing_url)

        results.append(
            {
                "id": listing_id,
                "title": title,
                "slug_text": slug_text,
                "price": price,
                "url": listing_url,
                "image_url": image_url,
                "snippet": " | ".join(clean_snippet_parts[:10]),
                "description": description,
                "matches": [None, ""],
            }
        )

    print(f"Fetched {len(results)} organic listings for {keyword}")

    return results, False


def display_listing(item: dict) -> None:
    print(f"item        : {item['title']}")
    print(f"price       : {item['price']}")
    print(f"url         : {item['url']}")
    print(f"description : {item['description']}")
    print()


def main():
    search = input("input search: ")
    min_price = input("minimum price (or empty): ").strip("$")
    min_price = float(min_price) if min_price else None
    max_price = input("maximum price (or empty): ").strip("$")
    max_price = float(max_price) if max_price else None
    condition = input("condition [NEW|USED|empty]: ").upper()

    print(
        f"searching url:\n{build_search_url(search, min_price, max_price, condition)}"
    )

    listings, _ = fetch_listings(search, min_price, max_price, condition)
    input("enter to continue")

    for item in listings:
        display_listing(item)


if __name__ == "__main__":
    main()
