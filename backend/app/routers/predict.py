from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from app.db.neo4j import run_read
from app.gnn import is_ready, predict_pair
from app.models import LiteratureArticle, LiteratureEvidence, PairPrediction
from app.properties import get_properties
from ml.validate_literature import classify, pubmed_fetch, pubmed_search

router = APIRouter(prefix="/predict", tags=["predict"])

CONFIDENCE_THRESHOLD = 0.8  


def _known_interaction_types(id1: str, id2: str) -> list[str]:
    """Distinct interaction type(s) documented between the pair, if any."""
    rows = run_read(
        """
        MATCH (a:Drug {id: $a})-[r:INTERACTS_WITH]-(b:Drug {id: $b})
        RETURN DISTINCT r.type AS type
        """,
        a=id1.upper(),
        b=id2.upper(),
    )
    return sorted(row["type"] for row in rows)


@router.get("/pair", response_model=PairPrediction, summary="Predict interaction confidence for a drug pair")
def predict(
    drug1: str = Query(..., description="DrugBank id of the first drug"),
    drug2: str = Query(..., description="DrugBank id of the second drug"),
) -> PairPrediction:
    """Score two drugs with the trained GraphSAGE model."""

    if not is_ready():
        raise HTTPException(status_code=503, detail="Model not trained yet — run ml/train.py")
    if drug1.upper() == drug2.upper():
        raise HTTPException(status_code=400, detail="Choose two different drugs")

    confidence = predict_pair(drug1, drug2)
    if confidence is None:
        raise HTTPException(status_code=404, detail="One or both drugs are not in the dataset")

    p1 = get_properties(drug1)
    p2 = get_properties(drug2)
    known_types = _known_interaction_types(drug1, drug2)
    return PairPrediction(
        drug1_id=drug1.upper(),
        drug1_name=p1["name"] if p1 else drug1.upper(),
        drug2_id=drug2.upper(),
        drug2_name=p2["name"] if p2 else drug2.upper(),
        confidence=round(confidence, 4),
        threshold=CONFIDENCE_THRESHOLD,
        predicted_interaction=confidence >= CONFIDENCE_THRESHOLD,
        is_known_interaction=len(known_types) > 0,
        interaction_types=known_types,
    )


@router.get("/literature", response_model=LiteratureEvidence, summary="PubMed literature check for a drug pair")
def literature(
    drug1: str = Query(..., description="DrugBank id of the first drug"),
    drug2: str = Query(..., description="DrugBank id of the second drug"),
) -> LiteratureEvidence:
    """Search PubMed for articles co-mentioning both drugs and classify the evidence."""
    
    p1 = get_properties(drug1)
    p2 = get_properties(drug2)
    if p1 is None or p2 is None:
        raise HTTPException(status_code=404, detail="One or both drugs are not in the dataset")
    if drug1.upper() == drug2.upper():
        raise HTTPException(status_code=400, detail="Choose two different drugs")

    try:
        total, pmids = pubmed_search(p1["name"], p2["name"])
        articles = pubmed_fetch(pmids)
    except Exception as exc:  
        raise HTTPException(status_code=502, detail=f"PubMed lookup failed: {exc}") from exc

    result = classify(articles, p1["name"], p2["name"], total)
    return LiteratureEvidence(
        drug1_id=drug1.upper(),
        drug1_name=p1["name"],
        drug2_id=drug2.upper(),
        drug2_name=p2["name"],
        classification=result["classification"],
        article_count=result["articleCount"],
        examined=result["examined"],
        supporting_articles=result["supportingArticles"],
        conflicting_articles=result["conflictingArticles"],
        co_mention_only=result["coMentionOnly"],
        evidence=[LiteratureArticle(**e) for e in result["evidence"]],
    )
