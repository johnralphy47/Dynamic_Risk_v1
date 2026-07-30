from state import DynamicRiskState

def conflict_agent(state: DynamicRiskState):
    print("Running Conflict Agent...")
    return {
        "conflict_detected": False,
        "conflict_reason": "",
    }