"""
============================================================
Q4: Bayesian Networks — Implementation from Scratch
============================================================
Domain: Medical Diagnosis (Flu / Cold / Allergy detection)

WHAT IS A BAYESIAN NETWORK?
─────────────────────────────
A Bayesian Network (BN) is a Directed Acyclic Graph (DAG) where:
  - Each NODE   = a random variable (e.g. HasFlu, Fever)
  - Each EDGE   = a direct causal/probabilistic influence
  - Each node has a CPT (Conditional Probability Table):
      P(node | parents)

TOOLS FOR BAYESIAN NETWORKS:
  1. pgmpy     (Python) — full BN library, supports inference + learning
  2. bnlearn    (R)     — comprehensive BN learning package
  3. Netica     (GUI)   — visual BN editor
  4. Hugin      (GUI)   — commercial BN tool
  5. GeNIe      (GUI)   — free academic BN tool
  6. PyMC       (Python)— probabilistic programming with BNs

This implementation builds a BN from scratch without external
libraries to demonstrate the core mechanics clearly.

EXAMPLE DOMAIN: Medical Symptom Diagnosis
──────────────────────────────────────────
Variables:
  Flu       — patient has flu          P(Flu=T) = 0.05
  Cold      — patient has a cold       P(Cold=T) = 0.20
  Allergy   — patient has allergy      P(Allergy=T) = 0.30
  Fever     — patient has fever        depends on Flu, Cold
  Runny Nose— patient has runny nose   depends on Cold, Allergy
  Headache  — patient has headache     depends on Flu

Network Structure:
  Flu ─────┬──→ Fever
  Cold ────┤
  Cold ────┬──→ RunnyNose
  Allergy ─┘
  Flu ─────────→ Headache
============================================================
"""

import itertools
from typing import Dict, List, Tuple, Optional




class BayesianNode:
    """
    A single node in a Bayesian Network.

    Stores:
      - name: variable name
      - parents: list of parent node names
      - cpt: Conditional Probability Table
              Key: tuple of parent truth values (True/False)
              Value: P(this node = True | parent values)
    """

    def __init__(self, name: str, parents: List[str], cpt: Dict):
        """
        name: variable name (string)
        parents: list of parent variable names
        cpt: dict mapping parent-value tuples to P(node=True | parents)
             e.g. {(True, False): 0.8, (False, True): 0.3, ...}
             For root nodes (no parents): {(): P(node=True)}
        """
        self.name = name
        self.parents = parents
        self.cpt = cpt

    def get_probability(self, value: bool, parent_values: Dict[str, bool]) -> float:
        """
        Return P(node=value | parent_values).
        parent_values: dict of {parent_name: True/False}
        """
        # Build the key as an ordered tuple of parent truth values
        key = tuple(parent_values[p] for p in self.parents)
        p_true = self.cpt[key]
        return p_true if value else (1.0 - p_true)

    def __repr__(self):
        return f"BayesianNode({self.name}, parents={self.parents})"




class BayesianNetwork:
    """
    A Bayesian Network: directed acyclic graph of BayesianNodes.

    Supports:
      1. Adding nodes with CPTs
      2. Computing joint probability of a full assignment
      3. Exact inference via Enumeration (Variable Elimination style)
      4. Simple most-likely diagnosis
    """

    def __init__(self, name: str = "BayesianNetwork"):
        self.name = name
        self.nodes: Dict[str, BayesianNode] = {}
        self._order: List[str] = []   # topological order

    def add_node(self, node: BayesianNode):
        """Add a node to the network."""
        self.nodes[node.name] = node
        self._order.append(node.name)

    def joint_probability(self, assignment: Dict[str, bool]) -> float:
        """
        Compute the joint probability of a complete variable assignment.
        P(X1=x1, X2=x2, ..., Xn=xn)
          = Π P(Xi=xi | parents(Xi)=their values in assignment)
        """
        prob = 1.0
        for name in self._order:
            node = self.nodes[name]
            parent_vals = {p: assignment[p] for p in node.parents}
            prob *= node.get_probability(assignment[name], parent_vals)
        return prob

    def enumerate_all(self, variables: List[str],
                       evidence: Dict[str, bool]) -> float:
        """
        Core enumeration algorithm for exact inference.
        Sums over all possible values of hidden variables.

        P(query | evidence) = α × Σ_hidden P(query, hidden, evidence)

        Base case: if no more variables, return joint prob of evidence.
        Recursive case: if variable is observed, fix it; else sum over both values.
        """
        if not variables:
            return self.joint_probability(evidence)

        var = variables[0]
        rest = variables[1:]

        if var in evidence:
            # Variable is observed: fix to evidence value
            return self.enumerate_all(rest, evidence)
        else:
            # Variable is hidden: sum over True and False
            total = 0.0
            for val in [True, False]:
                extended_evidence = dict(evidence)
                extended_evidence[var] = val
                total += self.enumerate_all(rest, extended_evidence)
            return total

    def query(self, query_var: str, query_val: bool,
              evidence: Dict[str, bool]) -> float:
        """
        Compute P(query_var=query_val | evidence) using enumeration.

        Steps:
          1. Compute P(query_var=True, evidence) by summing over hidden vars
          2. Compute P(query_var=False, evidence) by summing over hidden vars
          3. Normalise: P(T | e) = P(T,e) / [P(T,e) + P(F,e)]
        """
        all_vars = self._order

        # Compute unnormalised probability for query_val
        evidence_true  = dict(evidence); evidence_true[query_var]  = True
        evidence_false = dict(evidence); evidence_false[query_var] = False

        prob_true  = self.enumerate_all(all_vars, evidence_true)
        prob_false = self.enumerate_all(all_vars, evidence_false)

        normaliser = prob_true + prob_false
        if normaliser == 0:
            return 0.0

        p_true_given_evidence = prob_true / normaliser
        return p_true_given_evidence if query_val else (1 - p_true_given_evidence)

    def diagnose(self, evidence: Dict[str, bool]) -> Dict[str, float]:
        """
        For each disease node, compute P(disease=True | evidence).
        Returns a ranked diagnosis.
        """
        disease_nodes = ["Flu", "Cold", "Allergy"]
        results = {}
        for disease in disease_nodes:
            if disease in self.nodes:
                p = self.query(disease, True, evidence)
                results[disease] = round(p, 4)
        return dict(sorted(results.items(), key=lambda x: x[1], reverse=True))

    def print_network(self):
        print(f"\nBayesian Network: '{self.name}'")
        print("-" * 50)
        for name in self._order:
            node = self.nodes[name]
            print(f"\n  Node: {name}")
            print(f"    Parents: {node.parents if node.parents else 'None (root node)'}")
            print(f"    CPT:")
            if not node.parents:
                print(f"      P({name}=True)  = {node.cpt[()]:.3f}")
                print(f"      P({name}=False) = {1-node.cpt[()]:.3f}")
            else:
                header = " | ".join(node.parents)
                print(f"      {header} | P({name}=True)")
                print(f"      " + "-" * 35)
                for key, val in sorted(node.cpt.items()):
                    row = " | ".join(["T" if v else "F" for v in key])
                    print(f"      {row:20s} | {val:.3f}")


# ─────────────────────────────────────────────
#  BUILD THE MEDICAL DIAGNOSIS NETWORK
# ─────────────────────────────────────────────

def build_medical_bn() -> BayesianNetwork:
    """
    Build a Bayesian Network for medical symptom diagnosis.

    Nodes (topological order):
      Flu, Cold, Allergy     — root nodes (prior probabilities)
      Fever                  — depends on Flu, Cold
      RunnyNose              — depends on Cold, Allergy
      Headache               — depends on Flu
    """
    bn = BayesianNetwork("MedicalDiagnosisBN")

    # ── Root nodes (priors) ─────────────────────
    bn.add_node(BayesianNode(
        name="Flu",
        parents=[],
        cpt={(): 0.05}           # 5% chance of flu on any given day
    ))

    bn.add_node(BayesianNode(
        name="Cold",
        parents=[],
        cpt={(): 0.20}           # 20% chance of cold
    ))

    bn.add_node(BayesianNode(
        name="Allergy",
        parents=[],
        cpt={(): 0.30}           # 30% chance of allergy
    ))

    # ── Symptom nodes (conditional on diseases) ─
    # Fever: P(Fever | Flu, Cold)
    # Flu   Cold  P(Fever)
    # T     T     0.95  (both cause fever)
    # T     F     0.90  (flu strongly causes fever)
    # F     T     0.40  (cold sometimes causes fever)
    # F     F     0.01  (background fever rate)
    bn.add_node(BayesianNode(
        name="Fever",
        parents=["Flu", "Cold"],
        cpt={
            (True,  True):  0.95,
            (True,  False): 0.90,
            (False, True):  0.40,
            (False, False): 0.01
        }
    ))

    # RunnyNose: P(RunnyNose | Cold, Allergy)
    # Cold  Allergy  P(RunnyNose)
    # T     T        0.97
    # T     F        0.80  (cold causes runny nose)
    # F     T        0.70  (allergy causes runny nose)
    # F     F        0.05
    bn.add_node(BayesianNode(
        name="RunnyNose",
        parents=["Cold", "Allergy"],
        cpt={
            (True,  True):  0.97,
            (True,  False): 0.80,
            (False, True):  0.70,
            (False, False): 0.05
        }
    ))

    # Headache: P(Headache | Flu)
    # Flu   P(Headache)
    # T     0.85  (flu commonly causes headache)
    # F     0.15  (background headache rate)
    bn.add_node(BayesianNode(
        name="Headache",
        parents=["Flu"],
        cpt={
            (True,):  0.85,
            (False,): 0.15
        }
    ))

    return bn




def run_tests():
    print("=" * 60)
    print("TEST SUITE: Bayesian Network — Medical Diagnosis")
    print("=" * 60)

    bn = build_medical_bn()
    bn.print_network()

    # ── Test 1: Joint probability of specific assignment ──
    print("\n[Test 1] Joint probability: patient has Flu, Cold, no Allergy,")
    print("         has Fever, has RunnyNose, has Headache")
    assignment = {
        "Flu": True, "Cold": True, "Allergy": False,
        "Fever": True, "RunnyNose": True, "Headache": True
    }
    prob = bn.joint_probability(assignment)
    print(f"  P(Flu=T, Cold=T, Allergy=F, Fever=T, RunnyNose=T, Headache=T)")
    print(f"  = {prob:.6f}")
    assert 0 < prob < 1, "Joint probability must be between 0 and 1"
    print("  ✓ Passed")

    # ── Test 2: Prior probability sanity check ──
    print("\n[Test 2] Prior: P(Flu=True) with no evidence")
    p_flu = bn.query("Flu", True, evidence={})
    print(f"  P(Flu=True | no evidence) = {p_flu:.4f}")
    assert abs(p_flu - 0.05) < 0.001, f"Prior P(Flu) should be ~0.05, got {p_flu}"
    print("  ✓ Passed: Prior matches CPT value of 0.05")

    # ── Test 3: Fever raises flu probability ──
    print("\n[Test 3] Posterior: P(Flu=True | Fever=True)")
    p_flu_given_fever = bn.query("Flu", True, evidence={"Fever": True})
    print(f"  P(Flu=True | Fever=True)  = {p_flu_given_fever:.4f}")
    print(f"  P(Flu=True | no evidence) = 0.0500")
    assert p_flu_given_fever > 0.05, \
        "Flu probability should INCREASE given fever (explaining-away)"
    print("  ✓ Passed: Fever correctly raises flu probability")

    # ── Test 4: Diagnosis — patient with fever + headache ──
    print("\n[Test 4] Diagnosis: patient has Fever + Headache")
    evidence = {"Fever": True, "Headache": True}
    diagnosis = bn.diagnose(evidence)
    print(f"  Evidence: {evidence}")
    print(f"  Diagnosis (ranked by probability):")
    for disease, prob in diagnosis.items():
        bar = "█" * int(prob * 30)
        print(f"    {disease:10s}: {prob:.4f}  {bar}")
    # Flu causes both fever and headache → should be most likely
    assert diagnosis["Flu"] == max(diagnosis.values()), \
        "Flu should be most likely cause of fever+headache"
    print("  ✓ Passed: Flu correctly identified as top diagnosis for fever+headache")

    # ── Test 5: Diagnosis — patient with runny nose only ──
    print("\n[Test 5] Diagnosis: patient has RunnyNose only (no fever/headache)")
    evidence2 = {"RunnyNose": True, "Fever": False, "Headache": False}
    diagnosis2 = bn.diagnose(evidence2)
    print(f"  Evidence: {evidence2}")
    print(f"  Diagnosis (ranked by probability):")
    for disease, prob in diagnosis2.items():
        bar = "█" * int(prob * 30)
        print(f"    {disease:10s}: {prob:.4f}  {bar}")
    # Allergy/Cold cause runny nose; Flu less likely without fever
    assert diagnosis2["Flu"] < diagnosis2["Cold"] or \
           diagnosis2["Flu"] < diagnosis2["Allergy"], \
        "Flu should not be the dominant cause of runny nose alone"
    print("  ✓ Passed: Cold/Allergy ranked higher than Flu for runny nose without fever")

    # ── Test 6: Full symptom evidence ──
    print("\n[Test 6] Diagnosis: Fever=T, Headache=T, RunnyNose=T")
    evidence3 = {"Fever": True, "Headache": True, "RunnyNose": True}
    diagnosis3 = bn.diagnose(evidence3)
    print(f"  Evidence: {evidence3}")
    print(f"  Diagnosis:")
    for disease, prob in diagnosis3.items():
        bar = "█" * int(prob * 30)
        print(f"    {disease:10s}: {prob:.4f}  {bar}")
    print("  ✓ Passed: All three possible diseases assessed")

    # ── Test 7: Probability completeness (sums to 1) ──
    print("\n[Test 7] Verify: P(Flu=T|e) + P(Flu=F|e) = 1")
    p_t = bn.query("Flu", True,  evidence={"Fever": True})
    p_f = bn.query("Flu", False, evidence={"Fever": True})
    total = p_t + p_f
    print(f"  P(Flu=T|Fever=T) = {p_t:.6f}")
    print(f"  P(Flu=F|Fever=T) = {p_f:.6f}")
    print(f"  Sum              = {total:.6f}")
    assert abs(total - 1.0) < 1e-9, f"Probabilities must sum to 1, got {total}"
    print("  ✓ Passed: Probabilities sum to 1.0")

    print("\n" + "=" * 60)
    print("ALL BAYESIAN NETWORK TESTS PASSED ✓")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
