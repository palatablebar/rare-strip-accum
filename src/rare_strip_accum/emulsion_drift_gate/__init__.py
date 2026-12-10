"""Third-phase emulsion drift detection and outlier stage isolation subpackage."""

from .contracts import (
    EmulsionGateDecision,
    EmulsionGateRule,
    StageRiskAssessment,
)
from .service import EmulsionDriftGateService

__all__ = [
    "EmulsionDriftGateService",
    "EmulsionGateDecision",
    "EmulsionGateRule",
    "StageRiskAssessment",
]
