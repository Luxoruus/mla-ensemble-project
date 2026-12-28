"""The one result shape every service returns."""

from typing import Optional, TypedDict

READY = "ready"
SKIPPED = "skipped_insufficient_fields"
PENDING = "pending_model"


class Result(TypedDict):
    service_id: str
    disease_group: str
    kind: str  # "risk" or "subtype"
    status: str
    prediction: Optional[int]
    label: Optional[str]
    probability: Optional[float]
    probability_type: str  # "calibrated" or "model"
    risk_band: Optional[str]  # "low", "moderate", "high"; None for subtypes
    confidence_note: Optional[str]
    missing_fields: list  # form (canonical) field names
    explanations: Optional[list]


def make_result(service_id: str, disease_group: str, kind: str, probability_type: str,
                status: str, **values) -> Result:
    result = Result(
        service_id=service_id, disease_group=disease_group, kind=kind, status=status,
        prediction=None, label=None, probability=None, probability_type=probability_type,
        risk_band=None, confidence_note=None, missing_fields=[], explanations=None,
    )
    unknown = set(values) - set(result)
    if unknown:
        raise TypeError(f"Unknown result keys: {sorted(unknown)}")
    result.update(values)
    return result
