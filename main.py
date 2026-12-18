from src.tools.tools import web_search, scrape_url

results = scrape_url.invoke(
    "https://economictimes.indiatimes.com/markets/stocks/news/rs-7000-crore-bet-on-10-smallcap-stocks-where-indias-mutual-fund-managers-are-finding-their-next-opportunities/articleshow/136838524.cms"
)
print(results)