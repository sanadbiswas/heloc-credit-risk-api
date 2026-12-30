"""What the API accepts and what it returns."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from heloc_risk.config import SPECIAL_CODES, VALID_RANGES

NO_RECORD_CODE = -9


class Applicant(BaseModel):
    """One applicant's credit-bureau values."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    ExternalRiskEstimate: float = Field(examples=[72])
    MSinceOldestTradeOpen: float = Field(examples=[180])
    MSinceMostRecentTradeOpen: float = Field(examples=[8])
    AverageMInFile: float = Field(examples=[80])
    NumSatisfactoryTrades: float = Field(examples=[21])
    NumTrades60Ever2DerogPubRec: float = Field(examples=[0])
    NumTrades90Ever2DerogPubRec: float = Field(examples=[0])
    PercentTradesNeverDelq: float = Field(examples=[95])
    MSinceMostRecentDelq: float = Field(examples=[30])
    MaxDelq2PublicRecLast12M: float = Field(examples=[6])
    MaxDelqEver: float = Field(examples=[6])
    NumTotalTrades: float = Field(examples=[22])
    NumTradesOpeninLast12M: float = Field(examples=[1])
    PercentInstallTrades: float = Field(examples=[33])
    MSinceMostRecentInqexcl7days: float = Field(examples=[2])
    NumInqLast6M: float = Field(examples=[1])
    NumInqLast6Mexcl7days: float = Field(examples=[1])
    NetFractionRevolvingBurden: float = Field(examples=[30])
    NetFractionInstallBurden: float = Field(examples=[60])
    NumRevolvingTradesWBalance: float = Field(examples=[4])
    NumInstallTradesWBalance: float = Field(examples=[2])
    NumBank2NatlTradesWHighUtilization: float = Field(examples=[1])
    PercentTradesWBalance: float = Field(examples=[65])

    @field_validator("*")
    @classmethod
    def check_range(cls, value: float, info: ValidationInfo) -> float:
        """Reject values outside the data dictionary, but allow the special codes."""
        low, high = VALID_RANGES[info.field_name]
        too_high = high is not None and value > high
        if value not in SPECIAL_CODES and (value < low or too_high):
            limit = f"{low} or more" if high is None else f"between {low} and {high}"
            raise ValueError(f"must be {limit}, or one of the codes {SPECIAL_CODES}")
        return value

    def has_no_record(self) -> bool:
        """Return True when the bureau has nothing at all on this person."""
        return all(value == NO_RECORD_CODE for value in self.model_dump().values())


class Decision(BaseModel):
    """The API's answer."""

    decision: Literal["approve", "decline", "manual_review"]
    risk: float | None = Field(description="Predicted probability of default")
    cutoff: float
    reasons: list[str] = Field(description="What raised the risk most, strongest first")

    @classmethod
    def from_risk(cls, risk: float, cutoff: float, reasons: list[str]) -> Self:
        """Turn a risk into a decision."""
        decision = "approve" if risk <= cutoff else "decline"
        return cls(
            decision=decision, risk=round(risk, 4), cutoff=cutoff, reasons=reasons
        )
