from typing import TypedDict, List, Dict, Any, Optional


class DynamicRiskState(TypedDict):
    company_name: str
    memo_type: str
    request_id: str

    raw_data: Dict[str, Any]
    documents: List[Any]
    quant_result: Dict[str, Any]
    research_result: Dict[str, Any]
    sentiment_result: Dict[str, Any]
    pd_result: Dict[str, Any]
    macro_result: Dict[str, Any]
    synthesized_risk: Dict[str, Any]
    conflict_detected: bool
    conflict_reason: str
    memo: Dict[str, Any]
    analyst_feedback: Dict[str, Any]

    errors: List[str]