"""
core.py — Contractual Cores for Paradigm Ψ
============================================

A ``ContractualCore`` is the fundamental computational unit. Each core:

* Lives at a position in d-dimensional concept space
* Has velocity, activation, oscillation phase, and mass
* Carries a list of ``Axiom`` objects that define its behavioral contract
* Interacts only with neighbors inside its ``field_radius``
* Tracks its activation history for temporal analysis

``CoreFactory`` provides convenience constructors for typed cores and
random populations.
"""

import numpy as np
from enum import Enum
from typing import List, Dict, Optional
from .axioms import (
    Axiom, IdentityAxiom, AssociationAxiom, NegationAxiom,
    HierarchyAxiom, TransformationAxiom, ResonanceAxiom,
    InhibitionAxiom, IntegrationAxiom,
)


class CoreType(Enum):
    """The eight core archetypes, one per axiom family."""
    IDENTITY = 'identity'
    ASSOCIATION = 'association'
    NEGATION = 'negation'
    HIERARCHY = 'hierarchy'
    TRANSFORMATION = 'transformation'
    RESONANCE = 'resonance'
    INHIBITION = 'inhibition'
    INTEGRATION = 'integration'


class PhaseState(Enum):
    """Macroscopic phase of a core (mirrors CognitivePhase at single-core level)."""
    FLUID = 'fluid'
    MAGNETIC = 'magnetic'
    CRYSTAL = 'crystal'
    PLASMA = 'plasma'


# Default compatibility matrix between core types (symmetric, values in [-1, 1]).
# Positive = compatible (attract), Negative = incompatible (repel).
_DEFAULT_COMPAT: Dict[CoreType, Dict[CoreType, float]] = {
    CoreType.IDENTITY:       {CoreType.IDENTITY: 0.8, CoreType.ASSOCIATION: 0.6, CoreType.NEGATION: -0.5,
                              CoreType.HIERARCHY: 0.3, CoreType.TRANSFORMATION: 0.2, CoreType.RESONANCE: 0.4,
                              CoreType.INHIBITION: -0.3, CoreType.INTEGRATION: 0.5},
    CoreType.ASSOCIATION:    {CoreType.IDENTITY: 0.6, CoreType.ASSOCIATION: 0.9, CoreType.NEGATION: -0.7,
                              CoreType.HIERARCHY: 0.4, CoreType.TRANSFORMATION: 0.3, CoreType.RESONANCE: 0.6,
                              CoreType.INHIBITION: -0.2, CoreType.INTEGRATION: 0.7},
    CoreType.NEGATION:       {CoreType.IDENTITY: -0.5, CoreType.ASSOCIATION: -0.7, CoreType.NEGATION: 0.5,
                              CoreType.HIERARCHY: -0.3, CoreType.TRANSFORMATION: 0.1, CoreType.RESONANCE: -0.4,
                              CoreType.INHIBITION: 0.6, CoreType.INTEGRATION: -0.5},
    CoreType.HIERARCHY:      {CoreType.IDENTITY: 0.3, CoreType.ASSOCIATION: 0.4, CoreType.NEGATION: -0.3,
                              CoreType.HIERARCHY: 0.7, CoreType.TRANSFORMATION: 0.5, CoreType.RESONANCE: 0.2,
                              CoreType.INHIBITION: 0.1, CoreType.INTEGRATION: 0.4},
    CoreType.TRANSFORMATION: {CoreType.IDENTITY: 0.2, CoreType.ASSOCIATION: 0.3, CoreType.NEGATION: 0.1,
                              CoreType.HIERARCHY: 0.5, CoreType.TRANSFORMATION: 0.8, CoreType.RESONANCE: 0.3,
                              CoreType.INHIBITION: -0.1, CoreType.INTEGRATION: 0.4},
    CoreType.RESONANCE:      {CoreType.IDENTITY: 0.4, CoreType.ASSOCIATION: 0.6, CoreType.NEGATION: -0.4,
                              CoreType.HIERARCHY: 0.2, CoreType.TRANSFORMATION: 0.3, CoreType.RESONANCE: 0.9,
                              CoreType.INHIBITION: -0.3, CoreType.INTEGRATION: 0.5},
    CoreType.INHIBITION:     {CoreType.IDENTITY: -0.3, CoreType.ASSOCIATION: -0.2, CoreType.NEGATION: 0.6,
                              CoreType.HIERARCHY: 0.1, CoreType.TRANSFORMATION: -0.1, CoreType.RESONANCE: -0.3,
                              CoreType.INHIBITION: 0.4, CoreType.INTEGRATION: -0.4},
    CoreType.INTEGRATION:    {CoreType.IDENTITY: 0.5, CoreType.ASSOCIATION: 0.7, CoreType.NEGATION: -0.5,
                              CoreType.HIERARCHY: 0.4, CoreType.TRANSFORMATION: 0.4, CoreType.RESONANCE: 0.5,
                              CoreType.INHIBITION: -0.4, CoreType.INTEGRATION: 0.8},
}

# Default axiom set per core type
_TYPE_AXIOMS: Dict[CoreType, list] = {
    CoreType.IDENTITY:       [IdentityAxiom(0.8), IntegrationAxiom(0.05)],
    CoreType.ASSOCIATION:    [AssociationAxiom(0.4), IntegrationAxiom(0.08)],
    CoreType.NEGATION:       [NegationAxiom(0.6), InhibitionAxiom(0.04)],
    CoreType.HIERARCHY:      [HierarchyAxiom(0.3), IdentityAxiom(0.2)],
    CoreType.TRANSFORMATION: [TransformationAxiom(0.06), AssociationAxiom(0.1)],
    CoreType.RESONANCE:      [ResonanceAxiom(0.15), AssociationAxiom(0.1)],
    CoreType.INHIBITION:     [InhibitionAxiom(0.1), NegationAxiom(0.3)],
    CoreType.INTEGRATION:    [IntegrationAxiom(0.12), AssociationAxiom(0.15)],
}

# Default physical parameters per core type
_TYPE_PARAMS: Dict[CoreType, dict] = {
    CoreType.IDENTITY:       {'mass': 2.0, 'field_radius': 2.0, 'frequency': 0.5},
    CoreType.ASSOCIATION:    {'mass': 1.0, 'field_radius': 3.0, 'frequency': 1.0},
    CoreType.NEGATION:       {'mass': 1.5, 'field_radius': 2.5, 'frequency': 0.8},
    CoreType.HIERARCHY:      {'mass': 2.5, 'field_radius': 2.5, 'frequency': 0.3},
    CoreType.TRANSFORMATION: {'mass': 1.2, 'field_radius': 2.0, 'frequency': 1.5},
    CoreType.RESONANCE:      {'mass': 0.8, 'field_radius': 3.5, 'frequency': 2.0},
    CoreType.INHIBITION:     {'mass': 1.8, 'field_radius': 2.0, 'frequency': 0.6},
    CoreType.INTEGRATION:    {'mass': 1.0, 'field_radius': 3.0, 'frequency': 0.7},
}

HISTORY_MAX = 200  # Maximum activation history length


class ContractualCore:
    """
    A single core in the Paradigm Ψ concept space.

    Parameters
    ----------
    core_id : int
        Unique identifier.
    core_type : CoreType
        Archetype of this core.
    position : np.ndarray
        Initial position in R^d.
    axioms : list[Axiom]
        Behavioral contract.
    field_radius : float
        Interaction radius — only neighbors within this distance are visible.
    mass : float
        Inertial mass.
    frequency : float
        Natural oscillation frequency (rad / time-unit).
    activation : float
        Initial activation level ∈ [0, 1].
    """

    def __init__(
        self,
        core_id: int,
        core_type: CoreType,
        position: np.ndarray,
        axioms: Optional[List[Axiom]] = None,
        field_radius: float = 2.5,
        mass: float = 1.0,
        frequency: float = 1.0,
        activation: float = 0.0,
    ):
        self.id = core_id
        self.core_type = core_type

        self.position = np.array(position, dtype=np.float64)
        self.velocity = np.zeros_like(self.position)
        self.origin = self.position.copy()

        self.axioms: List[Axiom] = axioms if axioms is not None else []
        self.field_radius = field_radius
        self.compatibility: Dict[CoreType, float] = dict(_DEFAULT_COMPAT.get(core_type, {}))

        self.activation = float(np.clip(activation, 0.0, 1.0))
        self.phase = float(np.random.uniform(0, 2 * np.pi))
        self.frequency = frequency
        self.mass = mass

        self.phase_state = PhaseState.FLUID
        self.history: List[float] = [self.activation]

    # ------------------------------------------------------------------
    # Axiom evaluation
    # ------------------------------------------------------------------

    def apply_axioms(self, neighbors: list, topology) -> dict:
        """
        Evaluate all axioms and aggregate their outputs.

        Returns
        -------
        dict  — {force: np.ndarray, activation_delta: float, emit_signals: list}
        """
        dim = len(self.position)
        total_force = np.zeros(dim)
        total_activation_delta = 0.0
        all_signals: list = []

        for axiom in self.axioms:
            result = axiom.evaluate(self, neighbors, topology)
            total_force += result['force']
            total_activation_delta += result['activation_delta']
            all_signals.extend(result.get('emit_signals', []))

        return {
            'force': total_force,
            'activation_delta': total_activation_delta,
            'emit_signals': all_signals,
        }

    # ------------------------------------------------------------------
    # Physics integration
    # ------------------------------------------------------------------

    def update(self, force: np.ndarray, activation_delta: float, dt: float) -> None:
        """
        Update position, velocity, and activation using velocity-Verlet–like
        integration (symplectic, second-order).

        Parameters
        ----------
        force : np.ndarray
            Total force (energy gradient + axioms + noise − damping) already
            computed by the caller.
        activation_delta : float
            Sum of activation changes from axioms.
        dt : float
            Time step.
        """
        acceleration = force / self.mass

        # Velocity-Verlet: v(t+dt) = v(t) + a(t)*dt
        self.velocity += acceleration * dt
        # Position: x(t+dt) = x(t) + v(t+dt)*dt
        self.position += self.velocity * dt

        # Activation update (clamp to [0, 1])
        self.activation = float(np.clip(self.activation + activation_delta * dt, 0.0, 1.0))

        # Record history
        self.history.append(self.activation)
        if len(self.history) > HISTORY_MAX:
            self.history = self.history[-HISTORY_MAX:]

    # ------------------------------------------------------------------
    # Neighbor query
    # ------------------------------------------------------------------

    def get_neighbors_in_field(self, all_cores: list) -> list:
        """Return cores whose Euclidean distance is within ``field_radius``."""
        neighbors = []
        for other in all_cores:
            if other.id == self.id:
                continue
            dist = np.linalg.norm(self.position - other.position)
            if dist <= self.field_radius:
                neighbors.append(other)
        return neighbors

    # ------------------------------------------------------------------
    # Oscillation
    # ------------------------------------------------------------------

    def oscillate(self, dt: float) -> None:
        """Advance the oscillation phase by ω·dt (mod 2π)."""
        self.phase = (self.phase + self.frequency * dt) % (2.0 * np.pi)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def get_state(self) -> dict:
        """Serialize for visualization / JSON export."""
        return {
            'id': self.id,
            'core_type': self.core_type.name,       # uppercase: IDENTITY, ASSOCIATION, etc.
            'label': f"{self.core_type.name.lower()}_{self.id}",
            'position': self.position.tolist(),
            'velocity': self.velocity.tolist(),
            'activation': self.activation,
            'phase': self.phase,
            'frequency': self.frequency,
            'mass': self.mass,
            'field_radius': self.field_radius,
            'phase_state': self.phase_state.value,
            'origin': self.origin.tolist(),
        }


# ======================================================================
# Core Factory
# ======================================================================

class CoreFactory:
    """Factory for creating typed cores and random populations."""

    @staticmethod
    def create(
        core_type: CoreType,
        core_id: int,
        dim: int = 3,
        position: Optional[np.ndarray] = None,
        activation: float = 0.0,
        **kwargs,
    ) -> ContractualCore:
        """
        Create a single ``ContractualCore`` with type-appropriate axioms
        and default physical parameters.

        Extra ``**kwargs`` are forwarded to the ``ContractualCore`` constructor
        and can override any default.
        """
        if position is None:
            position = np.random.randn(dim) * 3.0

        params = dict(_TYPE_PARAMS.get(core_type, {}))
        params.update(kwargs)

        # Deep-copy axiom list so each core has its own instances
        axiom_templates = _TYPE_AXIOMS.get(core_type, [IntegrationAxiom()])
        axioms = [type(a).__new__(type(a)) for a in axiom_templates]
        for src, dst in zip(axiom_templates, axioms):
            dst.__dict__.update(src.__dict__)

        return ContractualCore(
            core_id=core_id,
            core_type=core_type,
            position=np.array(position, dtype=np.float64),
            axioms=axioms,
            field_radius=params.get('field_radius', 2.5),
            mass=params.get('mass', 1.0),
            frequency=params.get('frequency', 1.0),
            activation=activation,
        )

    @staticmethod
    def create_random_population(
        n: int,
        dim: int = 3,
        type_distribution: Optional[Dict[CoreType, float]] = None,
    ) -> List[ContractualCore]:
        """
        Create *n* randomly positioned cores.

        Parameters
        ----------
        n : int
            Number of cores.
        dim : int
            Dimensionality of concept space.
        type_distribution : dict, optional
            Mapping ``CoreType → probability``. If ``None`` an equal
            distribution over all eight types is used.
        """
        types = list(CoreType)
        if type_distribution is None:
            probs = np.ones(len(types)) / len(types)
        else:
            probs = np.array([type_distribution.get(t, 0.0) for t in types])
            probs /= probs.sum()

        chosen_types = np.random.choice(len(types), size=n, p=probs)

        cores: List[ContractualCore] = []
        for i in range(n):
            ct = types[int(chosen_types[i])]
            position = np.random.randn(dim) * 5.0
            activation = float(np.random.uniform(0.05, 0.5))
            core = CoreFactory.create(ct, core_id=i, dim=dim,
                                      position=position, activation=activation)
            cores.append(core)

        return cores
