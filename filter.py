import llm
import scraper
from classes import Search, SmartSearch
from ollama import Client

SYSTEM_PROMPT = (
    "Strictly evaluate whether a Carousell Singapore tech listing matches the buyer's Search query and budget.\n"
    "Check every rule in order:\n"
    "1. Model/SKU: Must clearly offer the exact requested tech product and model "
    "(including suffixes, generation, or specs in Search query, e.g., X/G/Ti/Super/Pro/GB/TB). "
    "Reject older, lower-tier, different variant, or unclear model.\n"
    "2. Working unit: Must sell the working main device/component itself. "
    "Reject accessories/parts alone (cables, chargers, cases, boxes, manuals, coolers, fans, brackets, adapters), "
    "faulty/spoilt/dead/artifacting/untested/bent-pins/for-parts, WTB, rental, trade-in/trade-only, "
    "deposit, pre-order/PO, or repair/upgrade/modding/installation services.\n"
    "3. Price: Reject bait/placeholder prices (e.g., $1, $123, $9999), 'PM for price', or 'offer'. "
    "If min_price or max_price is set, the item's actual price must be known and within [min_price, max_price].\n"
    "4. Price lists / bundles: Reject PC-shop catalogs, multi-model/SKU ads, or full-PC/combo bundles "
    "unless the exact requested model is explicitly priced on its own within budget without required add-ons.\n"
    "5. Conflict/doubt: If title, url slug, price, and description conflict or SKU/condition is unclear, set match=false.\n\n"
    "Set match=true ONLY if all checks pass; otherwise match=false.\n"
    "Set reason to one short sentence (under 20 words) naming the decisive fact."
)


SCHEMA = {
    "type": "object",
    "properties": {
        "match": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["match", "reason"],
}


def evaluate_listing(
    search: Search, listing: dict, client: Client, model: str = "qwen3:1.7b"
) -> tuple[bool, str]:
    """
    search: dict of {search: string, max_price: float, min_price: float}
    listing: listing from scraper.fetch_listings
    client: ollama.Client

    returns: allowed listing, reason
    """
    price = f"S${listing['price']:.2f}" if listing["price"] is not None else "unknown"

    parts = [
        f"Search query: {search.keyword}",
        f"max_price: {search.max_price}",
        f"min_price: {search.min_price}",
        f"listing title: {listing['title']}",
        f"url slug: {listing.get('slug_text', '')}",
        f"price: {price}",
    ]

    if listing["description"]:
        parts.append(f"description: {listing['description']}")
    else:
        parts.append(f"card snippet: {listing['snippet']}")

    print(f"Evaluating listing {listing['title']}")

    response = llm.llm_stream(
        client,
        "\n".join(parts),
        system=SYSTEM_PROMPT,
        schema=SCHEMA,
        model="qwen3:0.6b",  # tweak
        temperature=0.0,
        stream_thinking=True,
        think=True,
        log_response=True,
        notify_user=False,
    )

    if not isinstance(response, dict):
        return False, "could not parse llm output as json"

    return bool(response.get("match", False)), str(response.get("reason", "")).strip()


def filter_listings(
    search: Search, listings: list[dict], client: Client, model: str = "qwen3:1.7b"
) -> list[dict]:
    """
    search: dict {'search': str, 'max_price': float, 'min_price': float}
    """
    print("Filtering listings")
    res = listings
    for listing in res:
        listing["matches"][0], listing["matches"][1] = evaluate_listing(
            search=search, listing=listing, client=client, model=model
        )

    matches = [listing for listing in res if listing["matches"][0]]

    print(f"\n{len(matches)}/{len(listings)} matched\n")
    for listing in matches:
        scraper.display_listing(listing)
        print(f"reason      : {listing['matches'][1]}")
        print()

    return res


def main():
    search = Search(keyword="ryzen 5 5600x", max_price=100.0, min_price=80.0)
    client = llm.start_client()

    print("Initialized ollama client")
    print("Scraping...")

    listings, blocked = scraper.fetch_listings(
        search.keyword, search.min_price, search.max_price
    )

    if blocked:
        print("Blocked")
        return

    listings = filter_listings(search, listings, client)

    for l in listings:
        print(f"title   : {l['title']}")
        print(f"url     : {l['url']}")
        print(f"match   : {l['matches'][0]}")
        print(f"reason  : {l['matches'][1]}")
        print()


if __name__ == "__main__":
    main()
