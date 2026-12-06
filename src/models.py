"""Pydantic v2 domain schemas for the High-Precision Bond Pricing Engine."""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DayCountConvention(str, Enum):
    """Supported fixed-income day-count conventions."""

    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    THIRTY_360_US = "30/360_US"
    THIRTY_360_EU = "30E/360"


class CouponType(str, Enum):
    """Supported bond coupon structures."""

    FIXED = "FIXED"
    ZERO = "ZERO"
    FLOATING = "FLOATING"
    STEP_UP = "STEP_UP"


class BusinessDayConvention(str, Enum):
    """Business day adjustment conventions for coupon payment dates."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


class StubConvention(str, Enum):
    """Stub period placement conventions."""

    NONE = "NONE"
    SHORT_FIRST = "SHORT_FIRST"
    LONG_FIRST = "LONG_FIRST"
    SHORT_LAST = "SHORT_LAST"
    LONG_LAST = "LONG_LAST"


class StepUpCoupon(BaseModel):
    """Coupon rate step-up schedule entry."""

    model_config = ConfigDict(frozen=True)

    effective_date: date
    coupon_rate: float = Field(ge=0.0, le=5.0)


class CallScheduleEntry(BaseModel):
    """Embedded issuer call option exercise date and price."""

    model_config = ConfigDict(frozen=True)

    call_date: date
    call_price: float = Field(gt=0.0)


class AmortizationEntry(BaseModel):
    """Scheduled principal amortization repayment entry."""

    model_config = ConfigDict(frozen=True)

    payment_date: date
    principal_repayment: float = Field(gt=0.0)


class TermSheet(BaseModel):
    """Complete bond term sheet parsed dynamically from JSON/CSV or generators."""

    model_config = ConfigDict(frozen=True)

    bond_id: str = Field(min_length=1)
    issue_date: date
    maturity_date: date
    settlement_date: Optional[date] = None
    par_value: float = Field(default=1000.0, gt=0.0)
    coupon_type: CouponType = CouponType.FIXED
    coupon_rate: float = Field(default=0.0, ge=-0.1, le=5.0)
    frequency: int = Field(default=2)
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ISDA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    stub_convention: StubConvention = StubConvention.SHORT_FIRST
    first_coupon_date: Optional[date] = None
    penultimate_coupon_date: Optional[date] = None
    floating_spread: float = Field(default=0.0, ge=-1.0, le=2.0)
    step_up_schedule: list[StepUpCoupon] = Field(default_factory=list)
    amortization_schedule: list[AmortizationEntry] = Field(default_factory=list)
    call_schedule: list[CallScheduleEntry] = Field(default_factory=list)
    holidays: list[date] = Field(default_factory=list)
    market_clean_price: Optional[float] = Field(default=None, gt=0.0)
    market_dirty_price: Optional[float] = Field(default=None, gt=0.0)
    ytm_override: Optional[float] = None
    demand_elasticity_coeff: float = Field(default=-1.5, le=0.0)
    liquidity_spread_bps: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def validate_dates_and_conventions(self) -> TermSheet:
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be strictly after issue_date")
        if self.frequency not in (1, 2, 4, 12):
            raise ValueError("frequency must be one of {1, 2, 4, 12}")
        if self.settlement_date is not None and self.settlement_date < self.issue_date:
            raise ValueError("settlement_date cannot precede issue_date")
        if self.first_coupon_date is not None:
            if not (self.issue_date < self.first_coupon_date <= self.maturity_date):
                raise ValueError("first_coupon_date must lie in (issue_date, maturity_date]")
        if self.penultimate_coupon_date is not None:
            if not (self.issue_date <= self.penultimate_coupon_date < self.maturity_date):
                raise ValueError("penultimate_coupon_date must lie in [issue_date, maturity_date)")
        if (
            self.first_coupon_date is not None
            and self.penultimate_coupon_date is not None
            and self.first_coupon_date > self.penultimate_coupon_date
        ):
            raise ValueError("first_coupon_date cannot exceed penultimate_coupon_date")
        if self.market_clean_price is not None and self.market_dirty_price is not None:
            raise ValueError("Provide at most one of market_clean_price or market_dirty_price")
        if self.ytm_override is not None and self.ytm_override <= -float(self.frequency):
            raise ValueError(f"ytm_override must exceed -{self.frequency} for real discounting")
        total_amort = sum(entry.principal_repayment for entry in self.amortization_schedule)
        if total_amort > self.par_value + 1e-9:
            raise ValueError("Total scheduled amortization cannot exceed par_value")
        return self


class MarketCurve(BaseModel):
    """Zero-coupon yield curve with tenor-rate pillars."""

    model_config = ConfigDict(frozen=True)

    valuation_date: date
    tenors_years: list[float] = Field(min_length=1)
    zero_rates: list[float] = Field(min_length=1)
    day_count: DayCountConvention = DayCountConvention.ACT_365F

    @model_validator(mode="after")
    def validate_curve(self) -> MarketCurve:
        if len(self.tenors_years) != len(self.zero_rates):
            raise ValueError("tenors_years and zero_rates must have equal length")
        if self.tenors_years[0] < 0.0:
            raise ValueError("tenors_years must be non-negative")
        for idx in range(1, len(self.tenors_years)):
            if self.tenors_years[idx] <= self.tenors_years[idx - 1]:
                raise ValueError("tenors_years must be strictly increasing")
        return self


class CashFlowItem(BaseModel):
    """Single period cash-flow record."""

    model_config = ConfigDict(frozen=True)

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    accrual_factor: float
    time_to_payment_years: float
    fractional_periods: float
    notional_start: float
    coupon_rate: float
    coupon_amount: float
    principal_amount: float
    total_cash_flow: float
    is_stub: bool = False


class CashFlowSchedule(BaseModel):
    """Complete projected cash-flow schedule from settlement to effective maturity."""

    model_config = ConfigDict(frozen=True)

    bond_id: str
    settlement_date: date
    effective_maturity_date: date
    accrued_interest: float
    accrued_factor: float
    current_coupon_rate: float
    current_notional: float
    flows: list[CashFlowItem]


class ElasticityPoint(BaseModel):
    """Single point on the yield-shock / liquidity-shock price elasticity curve."""

    model_config = ConfigDict(frozen=True)

    yield_shock_bps: float
    spread_shock_bps: float
    shocked_price: float
    pct_price_change: float
    pct_demand_change: float
    implied_arc_elasticity: float
    yield_semi_elasticity: float


class ElasticityMetrics(BaseModel):
    """Price elasticity of demand and yield/liquidity shock sensitivity profile."""

    model_config = ConfigDict(frozen=True)

    point_price_elasticity: float
    yield_elasticity_of_price: float
    yield_elasticity_of_demand: float
    liquidity_shock_sensitivity_per_bp: float
    clearing_price_impact_10pct_bps: float
    elasticity_curve: list[ElasticityPoint]


class PricingResult(BaseModel):
    """Full deterministic valuation, risk sensitivity, and elasticity output."""

    model_config = ConfigDict(frozen=True)

    bond_id: str
    settlement_date: date
    effective_maturity_date: date
    dirty_price: float
    clean_price: float
    accrued_interest: float
    ytm: float
    ytm_converged: bool
    ytm_iterations: int
    ytm_solver_method: str
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float
    priced_to_call: bool
    cash_flow_count: int
    elasticity: ElasticityMetrics
