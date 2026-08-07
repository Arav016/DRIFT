from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from app.db.neo4j import run_read
from app.models import Drug, DrugProperties, InteractionEdge, NeighborsResponse
from app.properties import get_properties

router = APIRouter(prefix="/drugs", tags=["drugs"])


@router.get("/{drug_id}/properties", response_model=DrugProperties, summary="Molecular properties of a drug")
def drug_properties(drug_id: str) -> DrugProperties:
    """Return a drug's molecular properties."""

    props = get_properties(drug_id)
    if props is None:
        raise HTTPException(status_code=404, detail=f"Drug {drug_id} not found")
    return DrugProperties(
        drug_id=drug_id.upper(),
        name=props["name"],
        smiles=props["smiles"],
        pubchem_cid=props["cid"],
        molecular_weight=props["molecular_weight"],
        logp=props["logp"],
        tpsa=props["tpsa"],
        hbd=props["hbd"],
        hba=props["hba"],
        rotatable_bonds=props["rotatable_bonds"],
        structural_alerts=props["structural_alerts"],
    )


@router.get("/search", response_model=list[Drug], summary="Search drugs by name")

def search_drugs(
    q: str = Query(..., min_length=1, description="Case-insensitive name substring"),
    limit: int = Query(20, ge=1, le=100, description="Maximum results"),
) -> list[Drug]:
    """Search for drugs whose names contain the given substring """

    rows = run_read(
        """
        MATCH (d:Drug)
        WHERE toLower(d.name) CONTAINS toLower($q)
        RETURN d.id AS drugId, d.name AS name, d.degree AS degree,
               toLower(d.name) STARTS WITH toLower($q) AS isPrefix
        ORDER BY isPrefix DESC, d.degree DESC, d.name
        LIMIT $limit
        """,
        q=q,
        limit=limit,
    )
    return [Drug(drug_id=r["drugId"], name=r["name"], degree=r["degree"]) for r in rows]


@router.get("/{drug_id}", response_model=Drug, summary="Get a drug by DrugBank id")

def get_drug(drug_id: str) -> Drug:
    """Look up a single drug by its DrugBank accession"""

    rows = run_read(
        "MATCH (d:Drug {id: $id}) RETURN d.id AS drugId, d.name AS name, d.degree AS degree",
        id=drug_id.upper(),
    )
    if not rows:
        raise HTTPException(status_code=404, detail=f"Drug {drug_id} not found")
    r = rows[0]
    return Drug(drug_id=r["drugId"], name=r["name"], degree=r["degree"])


@router.get(
    "/{drug_id}/neighbors",
    response_model=NeighborsResponse,
    summary="Traverse a drug's interactions",
)

def get_neighbors(
    drug_id: str,
    type: str | None = Query(None, description="Filter to a single interaction type"),
    limit: int = Query(50, ge=1, le=500, description="Maximum edges to return"),
) -> NeighborsResponse:  
    """Return a drug's interacting neighbors and the edges connecting them."""

    drug_key = drug_id.upper()

    drug_rows = run_read(
        "MATCH (d:Drug {id: $id}) RETURN d.id AS drugId, d.name AS name, d.degree AS degree",
        id=drug_key,
    )
    if not drug_rows:
        raise HTTPException(status_code=404, detail=f"Drug {drug_id} not found")
    d = drug_rows[0]
    drug = Drug(drug_id=d["drugId"], name=d["name"], degree=d["degree"])

    total = run_read(
        """
        MATCH (d:Drug {id: $id})-[r:INTERACTS_WITH]-(:Drug)
        WHERE $type IS NULL OR r.type = $type
        RETURN count(r) AS total
        """,
        id=drug_key,
        type=type,
    )[0]["total"]

    rows = run_read(
        """
        MATCH (d:Drug {id: $id})-[r:INTERACTS_WITH]-(n:Drug)
        WHERE $type IS NULL OR r.type = $type
        RETURN n.id AS neighborId, n.name AS neighborName, n.degree AS neighborDegree,
               startNode(r).id AS sourceId, endNode(r).id AS targetId,
               r.type AS interactionType
        ORDER BY n.degree DESC, n.name
        LIMIT $limit
        """,
        id=drug_key,
        type=type,
        limit=limit,
    )

    neighbors: dict[str, Drug] = {}
    interactions: list[InteractionEdge] = []
    for r in rows:
        neighbors.setdefault(
            r["neighborId"],
            Drug(drug_id=r["neighborId"], name=r["neighborName"], degree=r["neighborDegree"]),
        )
        interactions.append(
            InteractionEdge(
                source_id=r["sourceId"],
                target_id=r["targetId"],
                interaction_type=r["interactionType"],
            )
        )
    # Return a node-link subgraph with most connected neighbors first and are capped by limit
    return NeighborsResponse( 
        drug=drug,
        neighbors=list(neighbors.values()),
        interactions=interactions,
        total_interactions=total,
        returned=len(interactions),
    )
