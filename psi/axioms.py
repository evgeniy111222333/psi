"""
axioms.py — Axiomatic Force Laws for Paradigm Ψ
=================================================

Defines the abstract ``Axiom`` base class and eight concrete axioms.
Each axiom evaluates a single force/activation rule given a core, its
neighbors, and the ambient topology. All forces are numpy vectors in the
same dimensionality as the core's position.

Concrete axioms
---------------
1. IdentityAxiom       — elastic restoring force toward origin
2. AssociationAxiom    — spring attraction to compatible neighbors
3. NegationAxiom       — electrostatic repulsion from incompatible neighbors
4. HierarchyAxiom      — subordination toward higher-activation neighbors
5. TransformationAxiom — fixed linear transform of neighbor activations
6. ResonanceAxiom      — sinusoidal coupling when phases align
7. InhibitionAxiom     — lateral inhibition / winner-take-all
8. IntegrationAxiom    — weighted superposition of neighbor activations
"""

from abc import ABC, abstractmethod
import numpy as np
from typing import List, Dict, Any


class Axiom(ABC):
    """Abstract base class for all axioms."""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def evaluate(self, core, neighbors: list, topology) -> dict:
        """
        Evaluate this axiom for *core* given its *neighbors* and *topology*.

        Returns
        -------
        dict with keys:
            force : np.ndarray   — force vector in R^d
            activation_delta : float — change to core.activation
            emit_signals : list  — signals to broadcast (for future use)
        """
        ...

    @staticmethod
    def _safe_direction(delta: np.ndarray) -> tuple:
        """Return (unit direction, magnitude). Zero-safe."""
        dist = np.linalg.norm(delta)
        if dist < 1e-12:
            return np.zeros_like(delta), 0.0
        return delta / dist, float(dist)

    @staticmethod
    def _zero_result(dim: int) -> dict:
        return {
            'force': np.zeros(dim),
            'activation_delta': 0.0,
            'emit_signals': [],
        }


# ======================================================================
# 1. Identity Axiom — elastic restoring force to origin
# ======================================================================

class IdentityAxiom(Axiom):
    """
    Resists displacement from the core's origin (birth position).

    Force = −k · (position − origin)

    This is a stabilising harmonic potential that anchors a core to its
    original location in concept space, preventing runaway drift.
    """

    def __init__(self, stiffness: float = 0.5):
        super().__init__('identity')
        self.stiffness = stiffness

    def evaluate(self, core, neighbors: list, topology) -> dict:
        displacement = core.position - core.origin
        force = -self.stiffness * displacement
        return {
            'force': force,
            'activation_delta': 0.0,
            'emit_signals': [],
        }


# ======================================================================
# 2. Association Axiom — spring attraction to compatible neighbors
# ======================================================================

class AssociationAxiom(Axiom):
    """
    Spring-like attraction toward neighbors with high compatibility.

    For each neighbor j with compatibility c_ij > 0:
        F_ij = c_ij · k · (r_j − r_i)

    Higher compatibility produces a stronger spring.
    """

    def __init__(self, spring_constant: float = 0.3):
        super().__init__('association')
        self.spring_constant = spring_constant

    def evaluate(self, core, neighbors: list, topology) -> dict:
        dim = len(core.position)
        force = np.zeros(dim)
        activation_delta = 0.0

        for nbr in neighbors:
            compat = core.compatibility.get(nbr.core_type, 0.0)
            if compat > 0:
                delta = nbr.position - core.position
                force += compat * self.spring_constant * delta
                # Slight activation boost from compatible neighbors
                activation_delta += 0.01 * compat * nbr.activation

        return {
            'force': force,
            'activation_delta': activation_delta,
            'emit_signals': [],
        }


# ======================================================================
# 3. Negation Axiom — electrostatic repulsion from incompatible neighbors
# ======================================================================

class NegationAxiom(Axiom):
    """
    Coulomb-like repulsion from neighbors with negative compatibility.

    For each neighbor j with compatibility c_ij < 0:
        F_ij = |c_ij| · k / (|r_j − r_i|² + ε) · (r_i − r_j)/|r_i − r_j|

    This pushes contradictory concepts apart, preventing collapse.
    """

    def __init__(self, repulsion_strength: float = 0.5, epsilon: float = 0.1):
        super().__init__('negation')
        self.repulsion_strength = repulsion_strength
        self.epsilon = epsilon

    def evaluate(self, core, neighbors: list, topology) -> dict:
        dim = len(core.position)
        force = np.zeros(dim)
        activation_delta = 0.0

        for nbr in neighbors:
            compat = core.compatibility.get(nbr.core_type, 0.0)
            if compat < 0:
                delta = core.position - nbr.position
                direction, dist = self._safe_direction(delta)
                repulsion = (abs(compat) * self.repulsion_strength
                             / (dist ** 2 + self.epsilon))
                force += repulsion * direction
                # Slight activation suppression from conflict
                activation_delta -= 0.005 * abs(compat) * nbr.activation

        return {
            'force': force,
            'activation_delta': activation_delta,
            'emit_signals': [],
        }


# ======================================================================
# 4. Hierarchy Axiom — subordination toward higher-activation neighbors
# ======================================================================

class HierarchyAxiom(Axiom):
    """
    Creates parent–child ordering by pulling cores toward neighbors
    with higher activation (gravitational subordination).

    F = Σ_j  (a_j − a_i) · (r_j − r_i)   for a_j > a_i

    Cores naturally organise into layers where more activated concepts
    attract less activated ones.
    """

    def __init__(self, attraction_strength: float = 0.2):
        super().__init__('hierarchy')
        self.attraction_strength = attraction_strength

    def evaluate(self, core, neighbors: list, topology) -> dict:
        dim = len(core.position)
        force = np.zeros(dim)
        activation_delta = 0.0

        for nbr in neighbors:
            diff_activation = nbr.activation - core.activation
            if diff_activation > 0:
                delta = nbr.position - core.position
                force += self.attraction_strength * diff_activation * delta
                # Subordinate cores gain a small activation boost from leaders
                activation_delta += 0.005 * diff_activation

        return {
            'force': force,
            'activation_delta': activation_delta,
            'emit_signals': [],
        }


# ======================================================================
# 5. Transformation Axiom — fixed linear transform of neighbor activations
# ======================================================================

class TransformationAxiom(Axiom):
    """
    Applies a fixed (non-learned) linear mapping to the vector of
    neighbor activations to compute an activation delta.

    activation_delta = w · Σ_j (T_j · a_j)

    The transform weights are drawn once from a standard normal and
    then frozen — this is a *structural* axiom, not a learning rule.
    """

    def __init__(self, weight: float = 0.05, seed: int = 42):
        super().__init__('transformation')
        self.weight = weight
        self._rng = np.random.RandomState(seed)
        self._transforms: Dict[int, float] = {}

    def _get_transform(self, nbr_id: int) -> float:
        """Lazily generate a fixed transform coefficient for a neighbor."""
        if nbr_id not in self._transforms:
            self._transforms[nbr_id] = float(self._rng.randn())
        return self._transforms[nbr_id]

    def evaluate(self, core, neighbors: list, topology) -> dict:
        dim = len(core.position)
        activation_delta = 0.0

        for nbr in neighbors:
            t = self._get_transform(nbr.id)
            activation_delta += self.weight * t * nbr.activation

        return {
            'force': np.zeros(dim),
            'activation_delta': activation_delta,
            'emit_signals': [],
        }


# ======================================================================
# 6. Resonance Axiom — sinusoidal phase coupling
# ======================================================================

class ResonanceAxiom(Axiom):
    """
    Boosts activation when the core's oscillation phase matches its
    neighbors' phases (Kuramoto-style coupling).

    activation_delta = k · Σ_j  a_j · cos(θ_i − θ_j)

    Also generates a small attractive force when phases are aligned.
    """

    def __init__(self, coupling: float = 0.1):
        super().__init__('resonance')
        self.coupling = coupling

    def evaluate(self, core, neighbors: list, topology) -> dict:
        dim = len(core.position)
        force = np.zeros(dim)
        activation_delta = 0.0

        for nbr in neighbors:
            phase_diff = core.phase - nbr.phase
            cos_phase = np.cos(phase_diff)
            # Activation boost proportional to phase alignment
            activation_delta += self.coupling * nbr.activation * cos_phase
            # Small attractive force when in-phase
            if cos_phase > 0:
                delta = nbr.position - core.position
                force += 0.05 * self.coupling * cos_phase * delta

        return {
            'force': force,
            'activation_delta': activation_delta,
            'emit_signals': [],
        }


# ======================================================================
# 7. Inhibition Axiom — lateral inhibition / winner-take-all
# ======================================================================

class InhibitionAxiom(Axiom):
    """
    When a core is strongly activated it suppresses its neighbors.
    This implements winner-take-all competition.

    activation_delta_self = +k · Σ_j max(0, a_i − a_j)   (boost winner)

    Emits inhibition signals that will reduce neighbor activations via
    the integration step. Here we model the *self-boost* side.
    """

    def __init__(self, inhibition_strength: float = 0.08):
        super().__init__('inhibition')
        self.inhibition_strength = inhibition_strength

    def evaluate(self, core, neighbors: list, topology) -> dict:
        dim = len(core.position)
        activation_delta = 0.0
        signals = []

        for nbr in neighbors:
            advantage = core.activation - nbr.activation
            if advantage > 0:
                # Self-boost: the winner gets stronger
                activation_delta += self.inhibition_strength * advantage
                # Emit inhibition signal to suppress neighbor
                signals.append({
                    'target': nbr.id,
                    'type': 'inhibit',
                    'strength': -self.inhibition_strength * advantage,
                })
            else:
                # Being suppressed by a stronger neighbor
                activation_delta += self.inhibition_strength * advantage * 0.5

        return {
            'force': np.zeros(dim),
            'activation_delta': activation_delta,
            'emit_signals': signals,
        }


# ======================================================================
# 8. Integration Axiom — weighted superposition of neighbor activations
# ======================================================================

class IntegrationAxiom(Axiom):
    """
    Activation converges to a weighted average of neighbor activations,
    implementing a superposition / merging of incoming signals.

    activation_delta = rate · (mean_neighbor_activation − a_i)
    """

    def __init__(self, integration_rate: float = 0.1):
        super().__init__('integration')
        self.integration_rate = integration_rate

    def evaluate(self, core, neighbors: list, topology) -> dict:
        dim = len(core.position)

        if not neighbors:
            return self._zero_result(dim)

        # Weighted mean using association strength as weight
        total_weight = 0.0
        weighted_sum = 0.0
        for nbr in neighbors:
            strength = topology.association_strength(core.id, nbr.id)
            w = max(strength, 0.01)
            weighted_sum += w * nbr.activation
            total_weight += w

        if total_weight < 1e-12:
            return self._zero_result(dim)

        mean_activation = weighted_sum / total_weight
        activation_delta = self.integration_rate * (mean_activation - core.activation)

        return {
            'force': np.zeros(dim),
            'activation_delta': activation_delta,
            'emit_signals': [],
        }
