"""PhysioCausal-MAS: Four-Layer Neuro-Symbolic Multi-Agent System for Hemodynamic Diagnosis.

Reference implementation corresponding to:
  "Treat the Cause, Not the Number: PhysioCausal-MAS for Hemodynamic Diagnosis"
"""

from physiocausal_mas.ontology import (
    AGENT_VIEWS,
    CLINICAL_MODIFIER_EDGES,
    CRISIS_SENTINELS,
    ENDOTYPES,
    ENDOTYPE_BASE_RATES,
    ENDOTYPE_PARENTS,
    IMMUTABLE_PHYS_CORE_EDGES,
    LATENT_MECHANISMS,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ENDOTYPES",
    "ENDOTYPE_BASE_RATES",
    "CRISIS_SENTINELS",
    "LATENT_MECHANISMS",
    "AGENT_VIEWS",
    "ENDOTYPE_PARENTS",
    "IMMUTABLE_PHYS_CORE_EDGES",
    "CLINICAL_MODIFIER_EDGES",
]
