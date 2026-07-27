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
