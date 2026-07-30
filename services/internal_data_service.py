from typing import Dict

class InternalDataService:
    @staticmethod
    def get_counterparty_data(company: Dict) -> Dict:

        return {
            "current_exposure": None,
            "credit_limit": None,
            "collateral": None,
            "internal_rating": None,
            "previous_reviews": [],
        }