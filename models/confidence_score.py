from dataclasses import dataclass


@dataclass(frozen=True)
class ConfidenceScore:
    score: float          # 0.0 – 1.0
    rationale: str

    def __post_init__(self):
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"ConfidenceScore must be between 0.0 and 1.0, got {self.score}")

    @property
    def label(self) -> str:
        if self.score >= 0.8:
            return "HIGH"
        if self.score >= 0.5:
            return "MEDIUM"
        return "LOW"
