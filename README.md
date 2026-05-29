# AI Programming Assignment

Implementation of core AI algorithms and systems as part of an Artificial Intelligence course.

---

## Contents

| File | Description |
|------|-------------|
| `q1_search_algorithms.py` | Minimax, Alpha-Beta, Heuristic Alpha-Beta, MCTS |
| `q2_travel_planner.py` | AI Travel Planner with Knowledge Base |
| `q3_knowledge_graphs.py` | Knowledge Graph with RDF triples and inference |
| `q4_bayesian_network.py` | Bayesian Network for medical diagnosis |

---

## Q1 — Game Search Algorithms

Implements four adversarial search algorithms tested on Tic-Tac-Toe.

**Minimax** — explores the full game tree. MAX picks the highest value, MIN picks the lowest. Optimal but slow at O(b^m).

**Alpha-Beta Search** — same result as Minimax but prunes branches that can't affect the outcome. Runs in O(b^(m/2)) best case — about 16x faster on a full Tic-Tac-Toe tree.

**Heuristic Alpha-Beta** — adds a depth cutoff and an evaluation function so the search doesn't have to reach terminal states. Useful for games too deep to solve completely.

**MCTS** — instead of evaluating positions with a formula, runs random simulations (rollouts) and uses win statistics to guide the search. Uses UCB1 to balance exploration vs exploitation.

```bash
python q1_search_algorithms.py
```

---

## Q2 — AI Travel Planner

A knowledge-based travel planner that takes a user profile and generates a personalised day-by-day itinerary.

The Knowledge Base stores facts about tourist places, food options, and hotels across cities in India and Europe. The inference engine scores each city against the user's interests, budget, travel style, season, and group type — then builds a plan city by city.

**User profile inputs:** budget, duration, interests, dietary preference, travel style, season, group type.

**Output:** ranked day plans with places, food, hotel, and cost per day.

```bash
python q2_travel_planner.py
```

---

## Q3 — Knowledge Graphs

Builds a Knowledge Graph using RDF-style triples: `(subject, predicate, object)`.

Example triples:
```
(TajMahal)  --[locatedIn]-->  (Agra)
(Agra)      --[locatedIn]-->  (India)
(India)     --[locatedIn]-->  (Asia)
```

Supports querying, transitive closure inference (so `TajMahal → Asia` gets inferred automatically), and BFS path finding between entities.

**Tools explored:** Protégé, Neo4j, RDFLib, NetworkX, Apache Jena, SPARQL.

```bash
python q3_knowledge_graphs.py
```

---

## Q4 — Bayesian Network

A Bayesian Network for medical symptom diagnosis built from scratch without external libraries.

**Network structure:**
```
Flu  ──┬──► Fever
Cold ──┘
Cold ──┬──► RunnyNose
Allergy┘
Flu  ──────► Headache
```

Each node has a Conditional Probability Table (CPT). Inference uses enumeration over hidden variables to compute posteriors like `P(Flu=True | Fever=True, Headache=True)`.

Sample output:
```
Evidence: Fever=True, Headache=True
  Flu     : 0.7551  ██████████████████████
  Cold    : 0.3803  ███████████
  Allergy : 0.3000  █████████
```

```bash
python q4_bayesian_network.py
```

---

## Requirements

No external libraries required. Pure Python 3.

```bash
python --version  # Python 3.8+
```

---

## Running All Tests

```bash
python q1_search_algorithms.py
python q2_travel_planner.py
python q3_knowledge_graphs.py
python q4_bayesian_network.py
```
