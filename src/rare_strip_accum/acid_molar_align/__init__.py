"""High-baseline molar acidity and partition-ratio alignment subpackage."""

from .contracts import (
    AcidAlignBatchResult,
    AlignRule,
    AlignedStageFeature,
    StageMomentStats,
)
from .service import AcidMolarAlignService

__all__ = [
    "AcidAlignBatchResult",
    "AcidMolarAlignService",
    "AlignRule",
    "AlignedStageFeature",
    "StageMomentStats",
]
