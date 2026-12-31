class SmartSearch:
    def __init__(
        self,
        keywords: list,
        exclude: list,
        max_price: float | None,
        min_price: float | None,
        match_criteria: str,
    ):
        self.keywords = keywords
        self.exclude = exclude
        self.min_price = min_price
        self.max_price = max_price
        self.match_criteria = match_criteria

    def as_dict(self):
        return {
            "keywords": self.keywords,
            "exclude": self.exclude,
            "min_price": self.min_price,
            "max_price": self.max_price,
            "match_criteria": self.match_criteria,
        }


class Search:
    def __init__(
        self,
        keyword: str,
        max_price: float | None,
        min_price: float | None,
        exclude: list | None = None,
        match_criteria: str | None = None,
    ):
        self.keyword = keyword
        self.exclude = exclude
        self.min_price = min_price
        self.max_price = max_price
        self.match_criteria = match_criteria

    def as_dict(self):
        return {
            "keyword": self.keyword,
            "exclude": self.exclude,
            "min_price": self.min_price,
            "max_price": self.max_price,
            "match_criteria": self.match_criteria,
        }
