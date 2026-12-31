import llm
import scraper
import smartsearch
from classes import *
from filter import filter_listings


def _parse_price(value: str) -> float | None:
    value = value.strip().removeprefix("$").replace(",", "")
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def main():
    client = llm.start_client()
    search_term = input("Describe your seearch: ").strip()
    if not search_term:
        return

    min_price = _parse_price(input("Min price (blank for none): "))
    max_price = _parse_price(input("Max price (blank for none): "))

    search = Search(
        keyword=search_term,
        min_price=min_price,
        max_price=max_price,
    )

    smartsearches = smartsearch.generate_smartsearch(
        search=search, client=client, model="qwen3:0.6b"
    )
    searches = smartsearch.smartsearch_to_searches(smartsearches)
    matches = []
    num_listings = 0

    for s in searches:
        listings, blocked = scraper.fetch_listings(s.keyword, s.min_price, s.max_price)

        if blocked:
            print("Blocked by Carousell.")
            return

        listings = filter_listings(
            search=search, listings=listings, client=client, model="qwen3:0.6b"
        )
        num_listings += len(listings)
        matches += [listing for listing in listings if listing["matches"][0]]

    print(f"\n{len(matches)}/{num_listings} matched\n")
    for listing in matches:
        scraper.display_listing(listing)
        print(f"reason      : {listing['matches'][1]}")
        print()


if __name__ == "__main__":
    main()
