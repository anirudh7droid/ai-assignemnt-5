"""
============================================================
Q3: Knowledge Graphs — Description, Tools, and Implementation
============================================================

WHAT IS A KNOWLEDGE GRAPH?
───────────────────────────
A Knowledge Graph (KG) is a structured representation of real-world
entities and the relationships between them, stored as a graph where:

  - NODES  = entities (people, places, concepts, objects)
  - EDGES  = relationships (typed, directed connections)
  - LABELS = types for nodes and edges

Core data model: TRIPLES  →  (Subject, Predicate, Object)
  e.g.  (Delhi, isCapitalOf, India)
        (Taj_Mahal, locatedIn, Agra)
        (Agra, partOf, India)

This is also called the Resource Description Framework (RDF).

FORMAL DEFINITION:
  A Knowledge Graph G = (E, R, T) where:
    E = set of entities (nodes)
    R = set of relation types
    T ⊆ E × R × E = set of triples (facts)

REAL-WORLD KNOWLEDGE GRAPHS:
  - Google Knowledge Graph    (powers search info panels)
  - Wikidata                  (open, community-maintained)
  - DBpedia                   (extracted from Wikipedia)
  - YAGO                      (combines Wikipedia + WordNet)
  - Freebase                  (acquired by Google)
  - Amazon Product Graph      (product recommendations)
  - Facebook Social Graph     (social connections)

TOOLS TO BUILD KGs:
  1. Protégé         — Ontology editor (OWL/RDF), used for Wine Ontology
  2. Neo4j           — Graph database with Cypher query language
  3. Apache Jena     — Java framework for RDF/SPARQL
  4. RDFLib (Python) — Pure Python RDF library (used below)
  5. NetworkX        — General graph library for KG construction in Python
  6. OpenKE          — Knowledge graph embedding framework
  7. SPARQL          — Query language for RDF knowledge graphs

APPLICATIONS:
  - Semantic search (Google, Bing)
  - Recommendation systems (Amazon, Netflix)
  - Question answering (IBM Watson)
  - Drug discovery (biomedical KGs)
  - Fraud detection (financial KGs)
  - Travel planning (this assignment!)
============================================================
"""



from collections import defaultdict
from typing import List, Tuple, Dict, Set




class KnowledgeGraph:
    """
    A simple in-memory Knowledge Graph based on RDF-style triples.
    Triple format: (subject, predicate, object)

    Supports:
      - Adding entities and relationships
      - Querying by subject, predicate, or object
      - Inference: transitive closure (e.g. if A→B and B→C, infer A→C)
      - Path finding between entities
    """

    def __init__(self, name: str = "KnowledgeGraph"):
        self.name = name
        # Store triples as set of (subject, predicate, object)
        self.triples: Set[Tuple[str, str, str]] = set()
        # Index for fast lookup
        self._sub_idx:  Dict[str, List[Tuple]] = defaultdict(list)
        self._pred_idx: Dict[str, List[Tuple]] = defaultdict(list)
        self._obj_idx:  Dict[str, List[Tuple]] = defaultdict(list)
        # Entity types
        self.entity_types: Dict[str, str] = {}

    # ── Core Operations ──────────────────────────────

    def add_entity(self, entity: str, entity_type: str):
        """Declare an entity with a type (e.g. 'Delhi', 'City')."""
        self.entity_types[entity] = entity_type

    def add_triple(self, subject: str, predicate: str, obj: str):
        """
        Add a fact triple (subject, predicate, object).
        e.g. add_triple('TajMahal', 'locatedIn', 'Agra')
        """
        triple = (subject, predicate, obj)
        if triple not in self.triples:
            self.triples.add(triple)
            self._sub_idx[subject].append(triple)
            self._pred_idx[predicate].append(triple)
            self._obj_idx[obj].append(triple)

    def query(self, subject=None, predicate=None, obj=None) -> List[Tuple]:
        """
        Flexible query: specify any combination of s/p/o.
        None = wildcard (match anything).
        Returns list of matching triples.
        """
        results = []
        for (s, p, o) in self.triples:
            if (subject   is None or s == subject)   and \
               (predicate is None or p == predicate) and \
               (obj       is None or o == obj):
                results.append((s, p, o))
        return results

    def get_related(self, entity: str, predicate: str = None) -> List[str]:
        """
        Return all entities related to `entity`.
        Optionally filter by predicate.
        """
        related = []
        for (s, p, o) in self._sub_idx.get(entity, []):
            if predicate is None or p == predicate:
                related.append(o)
        return related

    def get_incoming(self, entity: str, predicate: str = None) -> List[str]:
        """Return entities that point TO `entity`."""
        incoming = []
        for (s, p, o) in self._obj_idx.get(entity, []):
            if predicate is None or p == predicate:
                incoming.append(s)
        return incoming

    # ── Inference ────────────────────────────────────

    def infer_transitive(self, predicate: str):
        """
        Infer transitive closure for a given predicate.
        If (A, pred, B) and (B, pred, C) exist, infer (A, pred, C).
        Example: if Delhi isIn India, and India isIn Asia → Delhi isIn Asia
        """
        changed = True
        inferred = []
        while changed:
            changed = False
            triples_list = list(self.triples)
            for (s1, p1, o1) in triples_list:
                if p1 != predicate:
                    continue
                for (s2, p2, o2) in triples_list:
                    if p2 != predicate or s2 != o1:
                        continue
                    new_triple = (s1, predicate, o2)
                    if new_triple not in self.triples:
                        self.add_triple(s1, predicate, o2)
                        inferred.append(new_triple)
                        changed = True
        return inferred

    def find_path(self, start: str, end: str, max_depth: int = 4) -> List[str]:
        """
        BFS to find a relationship path between two entities.
        Returns the path as a list of (entity, predicate, entity) steps.
        """
        from collections import deque
        visited = {start}
        queue = deque([(start, [])])
        while queue:
            node, path = queue.popleft()
            if len(path) >= max_depth:
                continue
            for (s, p, o) in self._sub_idx.get(node, []):
                if o == end:
                    return path + [(s, p, o)]
                if o not in visited:
                    visited.add(o)
                    queue.append((o, path + [(s, p, o)]))
        return []  # no path found

    # ── Display ──────────────────────────────────────

    def stats(self):
        entities = set()
        for (s, p, o) in self.triples:
            entities.add(s); entities.add(o)
        predicates = set(p for (_, p, _) in self.triples)
        return {
            "triples":    len(self.triples),
            "entities":   len(entities),
            "predicates": len(predicates)
        }

    def print_triples(self, limit: int = 20):
        print(f"\nKnowledge Graph: '{self.name}'")
        print(f"  Stats: {self.stats()}")
        print(f"  Sample triples (up to {limit}):")
        for i, (s, p, o) in enumerate(sorted(self.triples)):
            if i >= limit:
                print(f"  ... ({len(self.triples) - limit} more)")
                break
            print(f"    ({s})  --[{p}]-->  ({o})")



def build_travel_kg() -> KnowledgeGraph:
    """
    Build a Knowledge Graph for the Travel domain.
    Models: cities, countries, attractions, food, and relationships.
    """
    kg = KnowledgeGraph("TravelKG")

    # ── Entity types ──────────────────────────────
    entities = {
        "India": "Country",   "France": "Country",  "Italy": "Country",
        "Delhi": "City",      "Agra": "City",        "Jaipur": "City",
        "Paris": "City",      "Rome": "City",
        "TajMahal": "Attraction",  "RedFort": "Attraction",
        "IndiaGate": "Attraction", "AmberFort": "Attraction",
        "EiffelTower": "Attraction", "Louvre": "Attraction",
        "Colosseum": "Attraction",
        "MughlaiCuisine": "Cuisine",   "RajasthaniCuisine": "Cuisine",
        "FrenchCuisine": "Cuisine",    "ItalianCuisine": "Cuisine",
        "Heritage": "Category", "Nature": "Category", "Adventure": "Category",
        "Asia": "Continent",   "Europe": "Continent",
    }
    for entity, etype in entities.items():
        kg.add_entity(entity, etype)

    # ── Geographic triples ────────────────────────
    kg.add_triple("Delhi",   "locatedIn",   "India")
    kg.add_triple("Agra",    "locatedIn",   "India")
    kg.add_triple("Jaipur",  "locatedIn",   "India")
    kg.add_triple("India",   "locatedIn",   "Asia")
    kg.add_triple("Paris",   "locatedIn",   "France")
    kg.add_triple("Rome",    "locatedIn",   "Italy")
    kg.add_triple("France",  "locatedIn",   "Europe")
    kg.add_triple("Italy",   "locatedIn",   "Europe")

    # ── Attraction triples ────────────────────────
    kg.add_triple("TajMahal",      "locatedIn", "Agra")
    kg.add_triple("TajMahal",      "category",  "Heritage")
    kg.add_triple("TajMahal",      "builtBy",   "ShahJahan")
    kg.add_triple("RedFort",       "locatedIn", "Delhi")
    kg.add_triple("RedFort",       "category",  "Heritage")
    kg.add_triple("IndiaGate",     "locatedIn", "Delhi")
    kg.add_triple("IndiaGate",     "category",  "Heritage")
    kg.add_triple("AmberFort",     "locatedIn", "Jaipur")
    kg.add_triple("AmberFort",     "category",  "Heritage")
    kg.add_triple("EiffelTower",   "locatedIn", "Paris")
    kg.add_triple("EiffelTower",   "category",  "Heritage")
    kg.add_triple("Louvre",        "locatedIn", "Paris")
    kg.add_triple("Louvre",        "category",  "Heritage")
    kg.add_triple("Colosseum",     "locatedIn", "Rome")
    kg.add_triple("Colosseum",     "category",  "Heritage")

    # ── Cuisine triples ───────────────────────────
    kg.add_triple("Delhi",   "famousFor", "MughlaiCuisine")
    kg.add_triple("Jaipur",  "famousFor", "RajasthaniCuisine")
    kg.add_triple("Paris",   "famousFor", "FrenchCuisine")
    kg.add_triple("Rome",    "famousFor", "ItalianCuisine")

    # ── Recommendation triples ────────────────────
    kg.add_triple("Heritage",  "recommendedFor", "HistoryLovers")
    kg.add_triple("Nature",    "recommendedFor", "AdventureLovers")
    kg.add_triple("TajMahal",  "bestSeason",     "Winter")
    kg.add_triple("Paris",     "bestSeason",     "Summer")
    kg.add_triple("Goa",       "bestSeason",     "Winter")

    return kg




def run_tests():
    print("=" * 60)
    print("TEST SUITE: Knowledge Graph")
    print("=" * 60)

    kg = build_travel_kg()
    kg.print_triples()

    # ── Test 1: Basic query ──
    print("\n[Test 1] Query: What is in Delhi?")
    results = kg.query(predicate="locatedIn", obj="Delhi")
    print(f"  In Delhi: {[s for (s,p,o) in results]}")
    assert len(results) >= 2, "Should find attractions in Delhi"
    print("  ✓ Passed")

    # ── Test 2: Get related entities ──
    print("\n[Test 2] What is Delhi famous for?")
    famous = kg.get_related("Delhi", "famousFor")
    print(f"  Delhi famousFor: {famous}")
    assert "MughlaiCuisine" in famous
    print("  ✓ Passed")

    # ── Test 3: Transitive inference ──
    print("\n[Test 3] Infer transitive 'locatedIn' (city → country → continent)")
    inferred = kg.infer_transitive("locatedIn")
    print(f"  Newly inferred triples: {inferred}")
    # After inference, Delhi should be in Asia
    delhi_in_asia = kg.query(subject="Delhi", predicate="locatedIn", obj="Asia")
    assert len(delhi_in_asia) > 0, "Delhi should be inferred to be in Asia"
    print(f"  Delhi is now known to be in Asia: {delhi_in_asia}")
    print("  ✓ Passed: Transitive inference works!")

    # ── Test 4: Path finding ──
    print("\n[Test 4] Find path from TajMahal to Asia")
    path = kg.find_path("TajMahal", "Asia")
    print(f"  Path: {path}")
    assert len(path) > 0, "Should find a path"
    path_str = " → ".join([f"{s} --[{p}]--> {o}" for (s,p,o) in path])
    print(f"  Full path: {path_str}")
    print("  ✓ Passed")

    # ── Test 5: Reverse lookup ──
    print("\n[Test 5] Which cities are in India?")
    cities_in_india = kg.query(predicate="locatedIn", obj="India")
    print(f"  Cities in India: {[s for (s,p,o) in cities_in_india]}")
    assert len(cities_in_india) >= 3
    print("  ✓ Passed")

    print("\n" + "=" * 60)
    print("ALL KNOWLEDGE GRAPH TESTS PASSED ✓")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
