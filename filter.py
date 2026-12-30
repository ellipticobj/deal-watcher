import llm
import scraper
from ollama import Client

SYSTEM_PROMPT = (
    "You are a shopping assistant that decides if a Carousell Singapore listing strictly matches the buyer's intent. "
    "REJECT immediately if it is:\n"
    "- An older, or slower model than requested.\n"
    "- A multi-model catalog/price list advertising numerous models as the listed price is usually bait\n"
    "- An accessory, box/manual or unrelated part individually without the wanted product\n"
    "- Faulty, broken, spoilt, WTB, rental, or upgrade/repair services\n"
    "- A misleading bundle/price placeholder.\n"
    "Give a concise 1-sentence reason"
)

SCHEMA = {
    "type": "object",
    "properties": {
        "match": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["match", "reason"],
}


def evaluate_listing(search: dict, listing: dict, client: Client) -> tuple[bool, str]:
    """
    search: dict of {search: string, max_price: float, min_price: float}
    listing: listing from scraper.fetch_listings
    client: ollama.Client

    returns: allowed listing, reason
    """
    price = f"S${listing['price']:.2f}" if listing["price"] is not None else "unknown"

    parts = [
        f"Search query: {search['search']}",
        f"max_price: {search['max_price']}",
        f"min_price: {search['min_price']}",
        f"listing title: {listing['title']}",
        f"url slug: {listing.get('slug_text', '')}",
        f"price: {price}",
    ]

    if listing["description"]:
        parts.append(f"description: {listing['description']}")
    else:
        parts.append(f"card snippet: {listing['snippet']}")

    print(f"Evaluating listing {listing['title']}")

    response = llm.llm_json(
        client,
        "\n".join(parts),
        system=SYSTEM_PROMPT,
        schema=SCHEMA,
        model="qwen3.5:4b",  # tweak
        notify_user=False,
    )
    return bool(response.get("match", True)), str(response.get("reason", "")).strip()


def main():
    search = {"search": "ryzen 5 5600x", "max_price": 200.0, "min_price": 20.0}
    client = llm.start_client()

    print("Initialized ollama client")
    print("Scraping...")

    listings, blocked = scraper.fetch_listings(
        search["search"], search["min_price"], search["max_price"]
    )

    if blocked:
        print("blocked")
        return

    print("Got listings")

    for listing in listings:
        match, reason = evaluate_listing(
            search,
            listing,
            client,
        )

        scraper.display_listing(listing)
        print(f"match : {match}")
        print(f"reason: {reason}")


if __name__ == "__main__":
    main()
