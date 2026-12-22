"""Rule-based retention suggestions. These are heuristics keyed to the customer's profile,
NOT model output, and are labelled that way in the UI."""
from __future__ import annotations


def suggest_actions(rec: dict, tier: str, limit: int = 3) -> list[str]:
    if tier == "Low":
        return []
    out: list[str] = []
    has_net = rec["InternetService"] != "No"
    if rec["Contract"] == "Month-to-month":
        out.append("Offer a discount for moving to a 1- or 2-year contract.")
    if rec["PaymentMethod"] == "Electronic check":
        out.append("Encourage automatic payment (card or bank transfer), e.g. with a small bill credit.")
    if has_net and rec["TechSupport"] == "No":
        out.append("Offer a free trial of Tech Support.")
    if has_net and rec["OnlineSecurity"] == "No":
        out.append("Offer a free trial of Online Security.")
    if rec["tenure"] <= 6:
        out.append("Schedule a proactive onboarding check-in call (new customer).")
    if rec["InternetService"] == "Fiber optic" and rec["MonthlyCharges"] >= 80:
        out.append("Review whether the current plan price fits their usage; offer a right-sizing option.")
    if tier == "Critical":
        out.insert(0, "Prioritise a personal call from the retention team this week.")
    return out[:limit]
