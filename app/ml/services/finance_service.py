"""
SmartCrop AI - Farm Finance ROI & Profitability Analytics Service
Computes pure Python economic unit metrics (Total Cost, Gross Margin, Net Profit, ROI %),
and evaluates viability with rule-based agronomic financial advice.
"""

from app.schemas.features import FinanceROIRequest, FinanceROIResponse

def calculate_farm_roi(req: FinanceROIRequest) -> FinanceROIResponse:
    seed = float(req.seed_cost)
    fert = float(req.fertilizer_cost)
    labor = float(req.labor_cost)
    machinery = float(req.machinery_cost or 0.0)
    other = float(req.other_cost or 0.0)
    revenue = float(req.expected_revenue)

    total_investment = seed + fert + labor + machinery + other
    net_profit = revenue - total_investment

    roi_percentage = 0.0
    if total_investment > 0:
        roi_percentage = round((net_profit / total_investment) * 100.0, 2)

    # Agronomic Financial Advice based on ROI thresholds
    crop_name = req.crop or "crop"
    if roi_percentage >= 50.0:
        advice = (
            f"Outstanding ROI of {roi_percentage}% for {crop_name}. Projected profit margin is exceptionally robust. "
            f"Consider forward contracting or pre-booking storage to lock in premium mandi prices."
        )
    elif roi_percentage >= 20.0:
        advice = (
            f"Healthy ROI of {roi_percentage}% for {crop_name}. Profitability exceeds the agricultural baseline (15%). "
            f"Optimize input procurement in bulk to reduce fertilizer and machinery expenses further."
        )
    elif roi_percentage > 0.0:
        advice = (
            f"Marginal ROI of {roi_percentage}% for {crop_name}. The operation yields a modest profit, but remains sensitive "
            f"to market price dips or pest outbreaks. Explore intercropping with short-duration pulses."
        )
    else:
        advice = (
            f"Negative ROI of {roi_percentage}% indicates a net financial loss of ₹{abs(net_profit):.2f}. "
            f"Urgent review required: investigate high labor or seed expenses, or explore alternative high-value cash crops."
        )

    return FinanceROIResponse(
        total_investment=round(total_investment, 2),
        expected_revenue=round(revenue, 2),
        net_profit=round(net_profit, 2),
        roi_percentage=roi_percentage,
        advice=advice
    )
