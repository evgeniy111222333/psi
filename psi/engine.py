"""
engine.py — Main Orchestrator for Paradigm Psi (v2)
=====================================================

Integrates ALL subsystems into a unified cognitive simulation:

    SimplicialComplex  --+
    SpatialHash        --+---> EnergySystem ---> PhaseDetector
    ContractualCores   --+         |                  |
                                   v                  v
                          TemporalHierarchy    Temperature
                                   |
                          SemanticField + CognitiveProcessor
                                   |
                              PsiEngine.step()

v2 additions:
- Semantic encoding (cores have meaning)
- Cognitive I/O (think-anneal-read cycle)
- Spatial hashing (O(k) neighbors)
- Emergent phase transitions
- True temporal multiplexing
"""

import numpy as np
import json
from typing import Optional, Dict, List, Callable

from .topology import SimplicialComplex
from .core import ContractualCore, CoreFactory, CoreType, PhaseState
from .energy import EnergySystem
from .phases import PhaseDetector, CognitivePhase
from .temporal import TemporalHierarchy, TemporalLevel
from .semantic import SemanticEncoder, SemanticField
from .cognition import CognitiveProcessor, CognitiveQuery, CognitiveResult


class PsiEngine:
    """
    Central orchestrator for the Paradigm Psi simulation.

    Parameters
    ----------
    dim : int
        Dimensionality of the concept space.
    n_cores : int
        Initial number of contractual cores.
    dt : float
        Base time step for Langevin dynamics.
    """

    def __init__(self, dim: int = 3, n_cores: int = 50, dt: float = 0.01):
        self.dim = dim
        self.dt = dt
        self.base_dt = dt
        self.step_count: int = 0
        self.state_history: List[dict] = []

        # --- Semantic encoder ---
        self.semantic_encoder = SemanticEncoder(dim=dim)
        self.semantic_field = SemanticField(self.semantic_encoder)

        # --- Create core population ---
        self.cores: List[ContractualCore] = CoreFactory.create_random_population(
            n=n_cores, dim=dim
        )

        # Register cores with semantic field
        for core in self.cores:
            label = f"{core.core_type.name.lower()}_{core.id}"
            self.semantic_field.register_core(core.id, label)

        # --- Build topology from core positions ---
        self.topology = SimplicialComplex()
        for core in self.cores:
            self.topology.add_vertex(
                vid=core.id,
                position=core.position.copy(),
                label=self.semantic_field.get_label(core.id),
                activation=core.activation,
            )

        # --- Energy system ---
        self.energy_system = EnergySystem(
            topology=self.topology,
            cores=self.cores,
            alpha=1.0,
            beta=0.5,
            gamma_w=0.8,
            delta=0.3,
            temperature=1.0,
            damping=0.5,
        )

        # --- Phase detector ---
        self.phase_detector = PhaseDetector(
            cores=self.cores,
            critical_temperature=0.5,
            contradiction_threshold=2.0,
            stability_threshold=0.6,
            gap_threshold=0.05,
        )

        # --- Temporal hierarchy ---
        self.temporal = TemporalHierarchy()

        # --- Cognitive processor ---
        self.cognition = CognitiveProcessor()
        self.cognition.set_engine(self)

        # --- Core map for fast lookup ---
        self._core_map: Dict[int, ContractualCore] = {c.id: c for c in self.cores}

        # --- Paused flag ---
        self.paused: bool = False

    # ------------------------------------------------------------------
    # Core map management
    # ------------------------------------------------------------------

    def _refresh_core_map(self):
        self._core_map = {c.id: c for c in self.cores}

    # ------------------------------------------------------------------
    # Concept injection
    # ------------------------------------------------------------------

    def inject_concept(
        self,
        position: Optional[np.ndarray] = None,
        label: str = "",
        core_type: CoreType = CoreType.IDENTITY,
        activation: float = 1.0,
    ) -> ContractualCore:
        """
        Add a new concept to the running simulation.

        If label is provided and position is None, uses semantic encoding
        to determine position automatically.
        """
        new_id = max((c.id for c in self.cores), default=-1) + 1

        # Semantic positioning
        if position is None and label:
            position = self.semantic_encoder.encode(label)
        elif position is None:
            position = np.random.randn(self.dim) * 2.0

        core = CoreFactory.create(
            core_type=core_type,
            core_id=new_id,
            dim=self.dim,
        )
        core.position = np.asarray(position, dtype=np.float64)
        core.origin = core.position.copy()
        core.activation = float(np.clip(activation, 0.0, 1.0))

        self.cores.append(core)
        self._refresh_core_map()

        # Register semantics
        actual_label = label or f"{core.core_type.name.lower()}_{core.id}"
        self.semantic_field.register_core(core.id, actual_label)

        # Register in topology
        self.topology.add_vertex(
            vid=core.id,
            position=core.position.copy(),
            label=actual_label,
            activation=core.activation,
        )

        # Refresh energy system
        self.energy_system.cores = self.cores
        self.energy_system._refresh_core_map()

        return core

    def inject_perturbation(self, energy: float = 1.0) -> None:
        """
        Inject chaotic energy to trigger a PLASMA phase transition.
        """
        self.energy_system.temperature = max(
            self.energy_system.temperature, energy * 2.0
        )
        for core in self.cores:
            core.velocity += np.random.randn(self.dim) * energy
            core.activation = float(np.clip(
                core.activation + np.random.uniform(-0.3, 0.3) * energy,
                0.0, 1.0,
            ))
            core.phase = np.random.uniform(0, 2 * np.pi)

    # ------------------------------------------------------------------
    # Cognitive I/O
    # ------------------------------------------------------------------

    def think(self, concepts: List[str], **kwargs) -> CognitiveResult:
        """
        High-level cognitive processing: inject concepts, anneal, read.

        This is the main 'intelligence' interface.

        Example
        -------
        >>> result = engine.think(['cat', 'dog', 'pet', 'fish', 'water', 'ocean'])
        >>> print(result.clusters)
        [{'concepts': ['cat', 'dog', 'pet'], 'coherence': 0.7, ...},
         {'concepts': ['fish', 'water', 'ocean'], 'coherence': 0.8, ...}]
        """
        return self.cognition.quick_query(concepts, **kwargs)

    def query(self, text: str) -> Dict[str, float]:
        """
        Activate cores semantically similar to the query text.

        Returns mapping of core_id -> activation boost.
        """
        return self.semantic_field.query_activate(
            text, self.cores, activation_strength=0.8, falloff=2.0
        )

    def readout(self) -> dict:
        """
        Read the current knowledge structure.

        Returns clusters, associations, and topological invariants.
        """
        clusters = self.semantic_field.readout_clusters(self.cores, self.topology)
        associations = self.semantic_field.readout_associations(self.cores, self.topology)

        try:
            betti = self.topology.betti_numbers(max_dim=2)
        except Exception:
            betti = [len(self.cores), 0, 0]

        try:
            euler = self.topology.euler_characteristic()
        except Exception:
            euler = 0

        return {
            'clusters': clusters,
            'associations': associations[:20],
            'betti': betti,
            'euler_characteristic': euler,
            'n_cores': len(self.cores),
            'n_edges': len(self.topology.simplices.get(1, set())),
            'n_triangles': len(self.topology.simplices.get(2, set())),
            'phase': self.phase_detector.current_phase.value,
            'regime': self.temporal.get_regime(),
        }

    # ------------------------------------------------------------------
    # Simulation loop
    # ------------------------------------------------------------------

    def step(self) -> dict:
        """
        Execute ONE full simulation step.

        Pipeline:
        1. Energy system step (Langevin dynamics + spatial hash)
        2. Phase detection (statistical mechanics indicators)
        3. Temperature update (smooth annealing)
        4. Temporal hierarchy update (5-level multiplexing)
        5. Apply temporal feedback
        6. Record state
        """
        if self.paused:
            return self.get_full_state()

        # 1. Langevin dynamics step
        energy_components = self.energy_system.step(self.dt)

        # 2. Detect cognitive phase
        try:
            betti = self.topology.betti_numbers(max_dim=2)
        except Exception:
            betti = [len(self.cores), 0, 0]

        phase = self.phase_detector.detect_phase(energy_components, betti)

        # 3. Update temperature
        new_temp = self.phase_detector.update_temperature(phase)
        self.energy_system.temperature = new_temp

        # 4. Feed signals to temporal hierarchy
        self.temporal.update(
            level_inputs={
                'total': energy_components.get('total', 0.0),
                'tension': energy_components.get('tension', 0.0),
                'uncertainty': energy_components.get('uncertainty', 0.0),
                'contradiction': energy_components.get('contradiction', 0.0),
                'kinetic': energy_components.get('kinetic', 0.0),
                'order_parameter': self.phase_detector.order_parameter(),
            },
            global_step=self.step_count,
        )

        # 5. Apply temporal feedback
        feedback = self.temporal.get_feedback()
        self.energy_system.temperature *= feedback.get('temperature_mod', 1.0)
        self.energy_system.damping *= feedback.get('damping_mod', 1.0)
        self.energy_system.damping = float(np.clip(self.energy_system.damping, 0.1, 5.0))
        self.dt = self.base_dt * feedback.get('dt_mod', 1.0)
        self.dt = float(np.clip(self.dt, 0.001, 0.1))

        # 6. Increment and record
        self.step_count += 1

        state = self.get_full_state()
        self.state_history.append({
            'step': self.step_count,
            'energy': energy_components,
            'phase': phase.value,
        })
        if len(self.state_history) > 200:
            self.state_history = self.state_history[-200:]

        return state

    def run(self, n_steps: int = 1000,
            callback: Optional[Callable] = None) -> None:
        """Run n_steps simulation steps."""
        for _ in range(n_steps):
            state = self.step()
            if callback is not None:
                callback(state)

    # ------------------------------------------------------------------
    # State serialization
    # ------------------------------------------------------------------

    def get_full_state(self) -> dict:
        """Complete state snapshot for visualization."""
        cores_state = []
        for c in self.cores:
            cs = c.get_state()
            cs['label'] = self.semantic_field.get_label(c.id)
            cores_state.append(cs)

        # Edges
        edges = []
        seen_edges: set = set()
        for vid, nbrs in self.topology._adjacency.items():
            for nbr_id in nbrs:
                edge_key = (min(vid, nbr_id), max(vid, nbr_id))
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    strength = self.topology.association_strength(vid, nbr_id)
                    edges.append([edge_key[0], edge_key[1], strength])

        # Energy
        try:
            _, energy_dict = self.energy_system.total_energy()
        except Exception:
            energy_dict = {
                'total': 0.0, 'tension': 0.0, 'uncertainty': 0.0,
                'contradiction': 0.0, 'kinetic': 0.0,
            }

        # Phase
        phase_state = self.phase_detector.get_state()

        # Topology
        try:
            betti = self.topology.betti_numbers(max_dim=2)
        except Exception:
            betti = [len(self.cores), 0, 0]

        topo_state = {
            'betti': betti,
            'n_vertices': len(self.topology.vertices),
            'n_edges': len(self.topology.simplices.get(1, set())),
            'n_triangles': len(self.topology.simplices.get(2, set())),
        }

        try:
            topo_state['euler_characteristic'] = self.topology.euler_characteristic()
        except Exception:
            topo_state['euler_characteristic'] = 0

        # Temporal
        temporal_state = self.temporal.get_all_states()

        return {
            'step': self.step_count,
            'cores': cores_state,
            'edges': edges,
            'energy': energy_dict,
            'phase': phase_state,
            'temporal': temporal_state,
            'topology': topo_state,
            'dt': self.dt,
            'paused': self.paused,
        }

    def to_json(self) -> str:
        """JSON serialization of full state."""
        state = self.get_full_state()
        return json.dumps(state, default=_json_default)

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False

    def reset(self, n_cores: int = 50):
        self.__init__(dim=self.dim, n_cores=n_cores, dt=self.base_dt)


# ======================================================================
# Utility
# ======================================================================

def _json_default(obj):
    """JSON serializer for numpy types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def create_demo_engine(n_cores: int = 50, dim: int = 3) -> PsiEngine:
    """
    Create a pre-configured PsiEngine with semantically meaningful seed concepts.
    """
    engine = PsiEngine(dim=dim, n_cores=n_cores, dt=0.01)

    # Seed with meaningful concept clusters
    seed_concepts = [
        ('perception', CoreType.RESONANCE),
        ('memory', CoreType.IDENTITY),
        ('reasoning', CoreType.HIERARCHY),
        ('association', CoreType.ASSOCIATION),
        ('creativity', CoreType.TRANSFORMATION),
        ('emotion', CoreType.RESONANCE),
        ('logic', CoreType.HIERARCHY),
        ('intuition', CoreType.INTEGRATION),
    ]

    for label, ctype in seed_concepts:
        engine.inject_concept(
            label=label,
            core_type=ctype,
            activation=0.9,
        )

    return engine
