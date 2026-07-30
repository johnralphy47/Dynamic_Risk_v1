from typing import Dict

class MarketService:
    @staticmethod
    def get_market_data(company: Dict) -> Dict:
        return {
            "stock_price": None,
            "market_cap": None,
            "enterprise_value": None,
            "currency": None,
            "bond_yield": None,
            "cds_spread": None,
        }