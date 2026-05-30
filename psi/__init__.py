"""
Paradigm Psi — Topological-Energy Intelligence
================================================

A novel cognitive architecture based on energy minimization,
simplicial topology, and emergent phase transitions.

Modules
-------
- topology   : Simplicial complex with Betti numbers and persistent homology
- core       : Contractual cores with 8 axiom types
- axioms     : Physics-based behavioral axioms
- energy     : Langevin dynamics with spatial hashing
- phases     : Emergent phase detection (FLUID/MAGNETIC/CRYSTAL/PLASMA)
- temporal   : 5-level temporal hierarchy with multiplexing
- spatial    : Spatial hash grid for O(k) neighbor queries
- semantic   : Character n-gram embeddings for semantic encoding
- cognition  : Think-anneal-read cognitive processing cycle
- engine     : Main orchestrator (PsiEngine)
"""

from .engine import PsiEngine, create_demo_engine
from .core import CoreType, PhaseState, ContractualCore
from .cognition import CognitiveQuery, CognitiveResult, CognitiveProcessor
from .semantic import SemanticEncoder, SemanticField
from .phases import CognitivePhase
from .temporal import TemporalLevel

__version__ = "2.0.0"
__all__ = [
    'PsiEngine', 'create_demo_engine',
    'CoreType', 'PhaseState', 'ContractualCore',
    'CognitiveQuery', 'CognitiveResult', 'CognitiveProcessor',
    'SemanticEncoder', 'SemanticField',
    'CognitivePhase', 'TemporalLevel',
]
