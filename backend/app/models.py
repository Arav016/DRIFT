from __future__ import annotations

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

class CamelModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

class Drug(CamelModel):
    """A single drug node."""
    drug_id: str
    name: str
    degree: int

class InteractionEdge(CamelModel):
    """One INTERACTS_WITH relationship, in its stored direction."""
    source_id: str
    target_id: str
    interaction_type: str


class NeighborsResponse(CamelModel):
    """A drug together with its interacting neighbors and the connecting edges."""
    drug: Drug
    neighbors: list[Drug]
    interactions: list[InteractionEdge]
    total_interactions: int
    returned: int    #returns the number of interactions in the response


class DrugProperties(CamelModel):
    """Molecular properties of a drug."""
    drug_id: str
    name: str
    smiles: str | None
    pubchem_cid: str | None
    molecular_weight: float | None
    logp: float | None
    tpsa: float | None
    hbd: int | None
    hba: int | None
    rotatable_bonds: int | None
    structural_alerts: list[str]


class PairPrediction(CamelModel):
    """GraphSAGE-predicted interaction confidence for a drug pair."""
    drug1_id: str
    drug1_name: str
    drug2_id: str
    drug2_name: str
    confidence: float
    threshold: float
    predicted_interaction: bool
    is_known_interaction: bool
    interaction_types: list[str]  # the known interaction type(s), if any


class LiteratureArticle(CamelModel):
    """One PubMed article and how it was classified."""
    pmid: str
    title: str
    label: str


class LiteratureEvidence(CamelModel):
    """PubMed literature evidence for an interaction between two drugs."""
    drug1_id: str
    drug1_name: str
    drug2_id: str
    drug2_name: str
    classification: str  # supported | conflicting | absent
    article_count: int
    examined: int
    supporting_articles: int
    conflicting_articles: int
    co_mention_only: int
    evidence: list[LiteratureArticle]
