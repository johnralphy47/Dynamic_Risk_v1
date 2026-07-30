from models.company import Company
from models.exceptions import CompanyNotFoundError

class CompanyService:
    companies = {
        "tesla": Company(
            company_name="Tesla, Inc.",
            ticker="TSLA",
            cik="1318605",
            exchange="NASDAQ",
            sector="Consumer Cyclical",
            industry="Auto Manufacturers",
            country="United States",
        ),
        "apple": Company(
            company_name="Apple Inc.",
            ticker="AAPL",
            cik="320193",
            exchange="NASDAQ",
            sector="Technology",
            industry="Consumer Electronics",
            country="United States",
        ),
        "microsoft": Company(
            company_name="Microsoft Corporation",
            ticker="MSFT",
            cik="789019",
            exchange="NASDAQ",
            sector="Technology",
            industry="Software",
            country="United States",
        )
    }

    @staticmethod
    def resolve(company_name: str) -> Company:
        key = company_name.strip().lower()

        if key not in CompanyService.companies:
            raise CompanyNotFoundError(
                f"Company '{company_name}' not found."
            )

        return CompanyService.companies[key]