# DRIFT — Drug Relationship and Interaction Forecasting Tool

A biomedical knowledge graph over **1,868 drugs** and **222,646 interactions** with GraphSAGE link prediction for surfacing novel drug-drug interaction candidates — plus on-demand validation against the published PubMed literature.

---

## Overview

Drug-drug interactions (DDIs) are a leading cause of adverse clinical events. Known interactions are documented — but the space of undiscovered interactions grows continuously as new drugs enter the market.

DRIFT treats this as a **link prediction problem on a graph**. It ingests drug-drug interaction data from DrugBank, enriches each drug with molecular descriptors computed from its chemical structure, stores everything as a labeled property graph in Neo4j, and trains a Graph Neural Network to score unknown drug pairs for interaction likelihood — surfacing candidate novel interactions not present in the source dataset. Predicted pairs can then be checked against PubMed for supporting literature.

---

## Results

| Metric | Value |
|---|---|
| Drug nodes in graph | 1,868 |
| Interaction edges in graph | 222,646 |
| Interaction types | 114 |
| Molecular node features (RDKit) | 16 |
| XGBoost baseline test AUROC | 0.9478 |
| **GraphSAGE test AUROC** | **0.9739** |
| GraphSAGE Average Precision | 0.9706 |
| AUROC improvement over non-graph baseline | **+0.0261** |
| Candidate pairs scored for novelty | 1,521,507 |
| Novel interaction candidates (confidence > 0.8) | 51,973 |

Train / validation / test split is 70 / 10 / 20 on unique undirected edges with 1:1 negative sampling. Both models are trained and evaluated on the *same* split, so the AUROC delta is a like-for-like comparison. Features are computed leakage-safe (from training edges only).

---

## Architecture

```
DrugBank DDI CSV
     │
     ▼
Preprocessing (pandas)              normalize · dedupe → 1,868 drugs · 222,646 interactions
     │
     ├───────────────► Molecular features
     │                 PubChem SMILES lookup → RDKit (6 descriptors + 10 structural alerts)
     ▼
Neo4j knowledge graph               Drug nodes + typed INTERACTS_WITH edges
     │
     ├────────────────────────────────────────┐
     ▼                                        ▼
FastAPI REST layer                    GraphSAGE link prediction (PyTorch Geometric)
 /drugs/search · /neighbors            train / evaluate vs. XGBoost baseline
 /drugs/{id}/properties                predict_novel  (confidence > 0.8)
 /predict/pair                         literature validation via PubMed
 /predict/literature
     │
     ▼
React + D3 frontend
 Dashboard          interactive force-directed graph explorer + molecular properties
 Prediction         pair interaction confidence + PubMed literature evidence
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Graph database | Neo4j 5 (Community Edition, Docker) |
| Graph ML | PyTorch Geometric (GraphSAGE) |
| Non-graph baseline | XGBoost |
| Molecular features | RDKit · PubChem REST API |
| Literature validation | PubMed E-utilities (NCBI) |
| Backend | FastAPI |
| Frontend | React 18 · D3.js v7 · Vite |
| Data processing | pandas |
| Local development | Docker (Neo4j container) |
| Deployment (target) | Railway (API) · Neo4j AuraDB (graph) · Vercel (frontend) |

---

## Setup

### Prerequisites

- Python 3.11+
- Node.js 18+
- Docker (for local Neo4j)

### 1. Environment

Copy `.env_example` to `.env`:

```
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password
```

### 2. Start Neo4j locally

```bash
docker-compose up -d neo4j          # Neo4j browser at http://localhost:7474
```

### 3. Install Python dependencies

```bash
cd backend
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Ingest data and build molecular features

The interaction data isn't included in this repository (see [Data Source](#data-source)). Download the multiple-type drug-drug interaction dataset (Yu, Mendeley Data, 2020), check that its terms fit your use, and save it as `backend/data/raw/DDI_data.csv` with the columns `drug1_id, drug2_id, drug1_name, drug2_name, interaction_type`. Then:

```bash
python scripts/preprocess.py            # clean + dedupe interactions
python scripts/load_graph.py            # load nodes + typed edges into Neo4j
python scripts/fetch_smiles.py          # resolve each drug to a SMILES via PubChem (cached)
python scripts/build_drug_features.py   # RDKit → 16 node features per drug
```

### 5. Train and evaluate the GNN

```bash
python ml/train.py                      # trains GraphSAGE, saves ml/checkpoints/graphsage.pt
python ml/evaluate.py                   # test AUROC / AP, compared to the XGBoost baseline
python ml/predict_novel.py              # scores all non-edges, saves candidates > 0.8
```

The XGBoost baseline (`ml/baseline.py`) is run separately to produce `baseline_metrics.json`, which `evaluate.py` compares against.

### 6. Start the API

```bash
uvicorn app.main:app --reload           # http://localhost:8000 — docs at /docs
```

### 7. Start the frontend

```bash
cd client
npm install
npm run dev                             # http://localhost:5173 (proxies /api → :8000)
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Liveness + Neo4j connectivity |
| GET | `/drugs/search?q=&limit=` | Autocomplete drug search by name |
| GET | `/drugs/{id}` | Drug by DrugBank id |
| GET | `/drugs/{id}/neighbors?limit=&type=` | Interaction subgraph (neighbors + typed edges) |
| GET | `/drugs/{id}/properties` | RDKit descriptors, structural alerts, SMILES / PubChem CID |
| GET | `/predict/pair?drug1=&drug2=` | GraphSAGE interaction confidence for a pair (100% + type if already known) |
| GET | `/predict/literature?drug1=&drug2=` | PubMed evidence: supported / conflicting / absent, with linked abstracts |

Responses use camelCase JSON keys.

---

## Frontend

Two views, in a warm editorial UI:

- **Dashboard** — the interactive knowledge-graph explorer. Search a drug (type-ahead autocomplete) to render its interaction network as a draggable, zoomable force-directed graph; a side panel shows the drug's molecular properties (molecular weight, LogP, TPSA, H-bond donors/acceptors, rotatable bonds, structural alerts, SMILES, PubChem CID). Click any node to travel across the graph.
- **Drug Interaction Prediction** — enter two drugs and get the GraphSAGE confidence. Pairs already documented in the dataset show **100%** with the actual interaction effect; unknown pairs show the predicted probability against the 0.8 threshold. A one-click **literature check** then pulls PubMed evidence for the pair.

---

## Key Design Decisions

**Why Neo4j over a relational database?**
Multi-hop traversal (all drugs connected to Warfarin within 2 interaction steps) is expensive in a relational model — recursive self-joins on a large table. In Neo4j it is a single Cypher statement that scales naturally with traversal depth.

**Why molecular features from chemical structure?**
Each drug is a node with a 16-dimensional feature vector computed by RDKit from its SMILES (6 physicochemical descriptors — molecular weight, LogP, TPSA, H-bond donors/acceptors, rotatable bonds — plus 10 structural alerts). SMILES are resolved from PubChem. This gives the GNN a chemistry-aware starting representation rather than a purely topological one.

**Why GraphSAGE?**
GraphSAGE learns node embeddings by aggregating neighborhoods, and is inductive — a new drug with features and neighbors can be embedded without full retraining, which matters as DrugBank grows.

**Why a non-graph baseline?**
An XGBoost classifier on simple pair features (degrees, preferential attachment, common neighbors, Jaccard) is a strong, transparent baseline. Beating it on the identical split (0.9739 vs 0.9478 AUROC) shows the GNN's lift comes from learned graph representation, not just hand-crafted features.

**Why literature validation?**
Novel predictions are hypotheses. The literature checker searches PubMed for articles co-mentioning both drugs and classifies the evidence (supported / conflicting / absent) with a transparent keyword heuristic, linking the source abstracts so a human can verify.

---

## Project Structure

```
drift/
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI app + router registration
│   │   ├── models.py               # Pydantic response models (camelCase)
│   │   ├── properties.py           # in-memory molecular-property lookup
│   │   ├── gnn.py                  # lazy, cached GraphSAGE scorer
│   │   ├── routers/
│   │   │   ├── drugs.py            # search / lookup / neighbors / properties
│   │   │   └── predict.py          # /predict/pair · /predict/literature
│   │   └── db/
│   │       └── neo4j.py            # Neo4j driver singleton + query helpers
│   ├── ml/
│   │   ├── dataset.py              # canonical 70/10/20 split + negative sampling
│   │   ├── gnn_data.py             # node features + PyG tensors
│   │   ├── model.py                # GraphSAGE encoder + MLP link decoder
│   │   ├── train.py                # training loop (early stopping)
│   │   ├── evaluate.py             # AUROC / AP + baseline comparison
│   │   ├── predict_novel.py        # score all non-edges > 0.8
│   │   └── validate_literature.py  # PubMed evidence checker
│   ├── scripts/
│   │   ├── preprocess.py           # DrugBank cleaning + dedupe
│   │   ├── load_graph.py           # Neo4j ingestion (idempotent MERGE)
│   │   ├── fetch_smiles.py         # PubChem SMILES resolver (cached, resumable)
│   │   └── build_drug_features.py  # RDKit descriptors + structural alerts
│   └── requirements.txt
├── client/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Dashboard.jsx        # interactive explorer (graph + properties)
│   │   │   ├── GraphExplorer.jsx    # D3 force-directed graph
│   │   │   ├── DrugSearch.jsx       # autocomplete search
│   │   │   ├── DrugProperties.jsx   # molecular property panel
│   │   │   ├── PredictionView.jsx   # pair prediction + literature evidence
│   │   │   ├── DrugPairInputs.jsx   # two-drug picker
│   │   │   └── GraphHero.jsx        # dashboard hero illustration
│   │   ├── pages/index.jsx          # app shell + nav
│   │   └── api.js                   # backend client
│   └── package.json
├── data/processed/                  # derived outputs (gitignored)
└── docker-compose.yml
```

---

## Data Source

The drug-drug interactions come from the multiple-type DDI dataset by Hui Yu ([Mendeley Data, 2020](https://data.mendeley.com/datasets/md5czfsfnd/1)), which is derived from [DrugBank](https://go.drugbank.com/). DrugBank's data is licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), so it may be used for non-commercial purposes with attribution; commercial use needs a licence from DrugBank. Drug identifiers (`DB…`) are DrugBank's.

**This repository contains code only.** The interaction dataset, the processed data and the trained model weights are not included: `backend/data/raw/` and the derived folders are gitignored, and anyone running DRIFT downloads the dataset themselves under its own terms. Chemical structures (SMILES) and literature are retrieved at run time from [PubChem](https://pubchem.ncbi.nlm.nih.gov/) and [PubMed](https://pubmed.ncbi.nlm.nih.gov/) via NCBI. DRIFT is a non-commercial student research project.

**This project is not intended for clinical use and is not medical advice.** GNN predictions are candidate signals for further investigation, not clinical conclusions. Don't use DRIFT to make decisions about medicines.
