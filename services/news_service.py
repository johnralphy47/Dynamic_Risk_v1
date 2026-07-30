from typing import Dict

class NewsService:
    @staticmethod
    def get_news(company: Dict) -> Dict:
        return {
            "articles": [],
            "press_releases": [],
            "analyst_reports": [],
        }