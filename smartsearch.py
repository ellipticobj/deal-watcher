import llm
import scraper

from classes import SmartSearch, Search
from ollama import Client

SYSTEM_PROMPT = (
    "You configure saved searches for Carousell Singapore (SGD)"
    "Carousell's search engine matches loosely when given broad words like 'amd', "
    "'intel', 'cpu', 'processor', 'gaming' or 'office'. Follow these rules strictly:\n"
    "1. keywords: 3 to 5 VERY SHORT, specific model/item phrases (1 to 3 words max, no filler words)."
    "Example for 'ryzen 5 5600 or similar': ['ryzen 5600', '5600x', '5700x', 'ryzen 7 5700'].\n"
    "2. exclude: 5 to 10 lowercase exclusion words/phrases for accessories, parts, faulty "
    "units, spam/promo posts, and services irrelevant to this item (e.g. for CPUs: 'cooler', "
    "'fan', 'heatsink', 'faulty', 'broken', 'spoilt', 'bent pin', 'repair').\n"
    "3. max_price: extract SGD max price if stated, else null"
    "4. min_price: extract SGD min price if stated, else, if max_price is stated and item isn't normally free, "
    "set a sensble anti-clickbait SGD floor (around 25-35% of max_price, e.g. 50 for a 150 CPU) to skip "
    "$1 promo posts and cheap accessories; else null.\n"
    "5. match_criteria: one concise sentence stating exactly what qualifies as a valid match "
    "and what unrelated/older models or shop spam to reject. "
)

SCHEMA = {
    "type": "object",
    "properties": {
        "keywords": {"type": "array", "items": {"type": "string"}},
        "exclude": {"type": "array", "items": {"type": "string"}},
        "min_price": {"type": ["number", "null"]},
        "max_price": {"type": ["number", "null"]},
        "match_criteria": {"type": "string"},
    },
    "required": ["keywords", "exclude", "min_price", "max_price", "match_criteria"],
}

DEFAULT_EXCLUDES = {}


def smartsearch_to_searches(smartsearch: SmartSearch) -> list[Search]:
    """
    converts smartsearch into list of searches
    """

    keywords = smartsearch.keywords
    searches = []

    for k in keywords:
        searches.append(
            Search(
                keyword=k,
                exclude=smartsearch.exclude,
                min_price=smartsearch.min_price,
                match_criteria=smartsearch.match_criteria,
                max_price=smartsearch.max_price,
            )
        )

    return searches


def generate_smartsearch(
    search: Search, client: Client, model: str = "qwen3.5:9b"
) -> SmartSearch:
    """
    uses an llm to generate a wider search that still matches the requirements

    search: {
        "keywords": str of user-input keywords
        "max_price": float of maximum price or None
        "min_price": float of minimum price or None
    }

    returns:
    {
        "keywords": list of keywords to search
        "exclude": list of words to exclude
        "max_price": float of maximum price
        "min_price": float of minimum price
        "match_criteria: str of description of what qualifies as a valid match, and what shouldnt be accepted (for filter llm)"
    }
    """
    print(f"Expanding search queries for '{search.as_dict()}'")

    res = llm.llm_stream(
        client,
        user=f"User search: {search.as_dict()}",
        system=SYSTEM_PROMPT,
        schema=SCHEMA,
        model=model,
        stream_thinking=True,
        think=True,
        temperature=0.2,
        notify_user=False,
        log_response=True,
    )

    if not res:
        print(f"Failed to expand user query: {search}")

        return {}

    print(res)

    min_price = res["min_price"]
    max_price = res["max_price"]

    # set min_price to none if its higher than max_price
    if min_price is not None and max_price is not None and min_price >= max_price:
        min_price = None

    return SmartSearch(
        keywords=res["keywords"],
        exclude=res["exclude"],
        max_price=max_price,
        min_price=min_price,
        match_criteria=res["match_criteria"],
    )


def main():
    inp = input("Search: ")
    maxp = input("Max price: ")
    minp = input("Min price: ")

    search = Search(
        keyword=inp,
        max_price=float(maxp) if maxp else None,
        min_price=float(minp) if minp else None,
        exclude=None,
        match_criteria=None,
    )

    client = llm.start_client()
    smartsearch = generate_smartsearch(search, client)

    print(f"Keywords: {smartsearch.as_dict()['keywords']}")
    print(f"Exclude: {smartsearch.as_dict()['exclude']}")
    print(f"Max price: {smartsearch.as_dict()['max_price']}")
    print(f"Min price: {smartsearch.as_dict()['min_price']}")
    print(f"Match criteria: {smartsearch.as_dict()['match_criteria']}")


if __name__ == "__main__":
    main()
