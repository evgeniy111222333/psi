"""
energy.py — Energy Minimization System for Paradigm Ψ  (v2)
=============================================================

Implements the ``EnergySystem`` that governs the physics of the concept
space.  The total energy is a weighted sum of four terms:

    E = alpha * E_tension + beta * E_uncertainty + gamma * E_contradiction + delta * E_kinetic

Dynamics follow the Langevin equation:

    m dv/dt = -nabla E - gamma_damp v + sqrt(2 gamma_damp kT dt) eta(t)

v2 changes:
- Uses ``SpatialHash`` for O(k) neighbor lookup (was O(n))
- Automatic higher-order simplex formation (triangles from mutual neighbors)
- Contradiction gradient added to force computation
- Vectorized energy computations where possible
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from .core import ContractualCore
from .topology import SimplicialComplex
from .spatial import SpatialHash


class EnergySystem:
    """
    Energy landscape and Langevin dynamics over a population of cores.

    Parameters
    ----------
    topology : SimplicialComplex
        The ambient simplicial complex.
    cores : list[ContractualCore]
        All cores in the simulation.
    alpha, beta, gamma_w, delta : float
        Weights for tension, uncertainty, contradiction, kinetic energy.
    temperature : float
        Thermal noise amplitude (Boltzmann kT).
    damping : float
        Velocity damping coefficient.
    """

    def __init__(
        self,
        topology: SimplicialComplex,
        cores: List[ContractualCore],
        alpha: float = 1.0,
        beta: float = 0.5,
        gamma_w: float = 0.8,
        delta: float = 0.3,
        temperature: float = 1.0,
        damping: float = 0.5,
    ):
        self.topology = topology
        self.cores = cores
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma_w
        self.delta = delta
        self.temperature = temperature
        self.damping = damping
        self.energy_history: List[dict] = []

        # Core lookup
        self._core_map: Dict[int, ContractualCore] = {c.id: c for c in cores}

        # Spatial hash for O(k) neighbor queries
        max_radius = max((c.field_radius for c in cores), default=3.0)
        self.spatial = SpatialHash(cell_size=max_radius)
        self.spatial.rebuild(self.cores)

        # Cached neighbor lists (rebuilt each step)
        self._neighbor_cache: Dict[int, list] = {}

        # Topology thresholds
        self.edge_connect_threshold = 3.0
        self.edge_disconnect_threshold = 5.0
        self.triangle_threshold = 3.5   # form 2-simplex when all 3 within this

    def _refresh_core_map(self) -> None:
        """Rebuild the id -> core lookup (call after adding/removing cores)."""
        self._core_map = {c.id: c for c in self.cores}

    def _rebuild_neighbors(self) -> None:
        """Rebuild spatial hash and cache neighbor lists for all cores."""
        self.spatial.rebuild(self.cores)
        self._neighbor_cache.clear()
        for core in self.cores:
            self._neighbor_cache[core.id] = self.spatial.query(core)

    def _get_neighbors(self, core: ContractualCore) -> list:
        """Get cached neighbors for a core."""
        if core.id in self._neighbor_cache:
            return self._neighbor_cache[core.id]
        return self.spatial.query(core)

    # ------------------------------------------------------------------
    # Energy components
    # ------------------------------------------------------------------

    def structural_tension(self) -> float:
        """
        E_tension = Sum_{i<j in range} k_ij * (d_actual - d_ideal)^2

        k_ij = |compatibility(i,j)| + 0.1   (spring stiffness)
        d_ideal = 2.0 / (|compat| + 0.1)    (high compat -> small ideal dist)
        """
        e_tension = 0.0
        seen = set()

        for core in self.cores:
            for nbr in self._get_neighbors(core):
                pair = (min(core.id, nbr.id), max(core.id, nbr.id))
                if pair in seen:
                    continue
                seen.add(pair)

                d_actual = np.linalg.norm(core.position - nbr.position)
                compat = core.compatibility.get(nbr.core_type, 0.0)
                abs_c = abs(compat)
                k_ij = abs_c + 0.1
                d_ideal = 2.0 / (abs_c + 0.1)
                e_tension += k_ij * (d_actual - d_ideal) ** 2

        return e_tension

    def uncertainty(self) -> float:
        """
        E_uncertainty = -Sum_i Sum_j p(j|i) log p(j|i)

        where p(j|i) = softmax of association strengths.
        """
        e_unc = 0.0
        for core in self.cores:
            neighbors = self._get_neighbors(core)
            if not neighbors:
                continue

            strengths = np.array([
                self.topology.association_strength(core.id, nbr.id)
                for nbr in neighbors
            ])

            strengths_shifted = strengths - np.max(strengths)
            exp_s = np.exp(strengths_shifted)
            total = exp_s.sum()
            if total < 1e-12:
                continue
            probs = exp_s / total

            log_probs = np.log(probs + 1e-30)
            e_unc -= float(np.sum(probs * log_probs))

        return e_unc

    def contradiction(self) -> float:
        """
        E_contradiction = Sum_{i<j} max(0, -compat(i,j)) * a_i * a_j

        Only counts pairs within interaction range.
        """
        e_contra = 0.0
        seen = set()

        for core in self.cores:
            for nbr in self._get_neighbors(core):
                pair = (min(core.id, nbr.id), max(core.id, nbr.id))
                if pair in seen:
                    continue
                seen.add(pair)

                compat = core.compatibility.get(nbr.core_type, 0.0)
                if compat < 0:
                    e_contra += abs(compat) * core.activation * nbr.activation

        return e_contra

    def kinetic_energy(self) -> float:
        """E_kinetic = 0.5 * Sum_i m_i * |v_i|^2."""
        return sum(
            0.5 * c.mass * float(np.dot(c.velocity, c.velocity))
            for c in self.cores
        )

    def total_energy(self) -> Tuple[float, dict]:
        """
        Compute the total weighted energy.

        Returns
        -------
        (total, components_dict)
        """
        tension = self.structural_tension()
        unc = self.uncertainty()
        contra = self.contradiction()
        kinetic = self.kinetic_energy()

        total = (self.alpha * tension + self.beta * unc
                 + self.gamma * contra + self.delta * kinetic)

        components = {
            'tension': tension,
            'uncertainty': unc,
            'contradiction': contra,
            'kinetic': kinetic,
            'total': total,
        }
        return total, components

    # ------------------------------------------------------------------
    # Force computation (analytical gradients)
    # ------------------------------------------------------------------

    def compute_forces(self) -> Dict[int, np.ndarray]:
        """
        Compute -nabla E for each core using analytical gradients.

        Includes:
        - Tension gradient:   2k(|r|-d_ideal) * r_hat
        - Contradiction gradient: repulsion between incompatible active cores
        """
        forces: Dict[int, np.ndarray] = {}

        for core in self.cores:
            dim = len(core.position)
            grad = np.zeros(dim)
            neighbors = self._get_neighbors(core)

            for nbr in neighbors:
                delta = core.position - nbr.position
                d_actual = np.linalg.norm(delta)
                if d_actual < 1e-12:
                    continue
                direction = delta / d_actual

                compat = core.compatibility.get(nbr.core_type, 0.0)
                abs_c = abs(compat)

                # Tension gradient
                k_ij = abs_c + 0.1
                d_ideal = 2.0 / (abs_c + 0.1)
                grad += self.alpha * 2.0 * k_ij * (d_actual - d_ideal) * direction

                # Contradiction gradient: repel incompatible active cores
                if compat < 0:
                    repulsion_strength = self.gamma * abs_c * core.activation * nbr.activation
                    # Gradient of repulsion: push apart (force along direction)
                    grad -= repulsion_strength / (d_actual + 0.1) * direction

            forces[core.id] = -grad

        return forces

    # ------------------------------------------------------------------
    # Simulation step
    # ------------------------------------------------------------------

    def step(self, dt: float) -> dict:
        """
        Execute ONE full simulation step (Langevin dynamics).

        1. Rebuild spatial hash and neighbor cache
        2. Compute energy-gradient forces (-nabla E)
        3. Compute axiom forces for each core
        4. Add Langevin thermal noise
        5. Apply velocity damping
        6. Update velocities, positions, activations
        7. Advance oscillation phases
        8. Update topology (edges + triangles)
        9. Record energy snapshot

        Returns the energy-component dictionary.
        """
        self._refresh_core_map()

        # 1. Rebuild spatial hash
        self._rebuild_neighbors()

        # 2. Energy-gradient forces
        energy_forces = self.compute_forces()

        # Precompute noise amplitude
        noise_amp = np.sqrt(2.0 * self.damping * max(self.temperature, 0.0) * dt)

        # Per-core update
        for core in self.cores:
            dim = len(core.position)
            neighbors = self._get_neighbors(core)

            # 3. Axiom forces
            axiom_result = core.apply_axioms(neighbors, self.topology)
            axiom_force = axiom_result['force']
            activation_delta = axiom_result['activation_delta']

            # Combined force
            f_energy = energy_forces.get(core.id, np.zeros(dim))
            f_total = f_energy + axiom_force

            # 4. Langevin noise
            noise = noise_amp * np.random.randn(dim)
            f_total += noise

            # 5. Damping
            f_total -= self.damping * core.velocity

            # 6. Physics update
            core.update(f_total, activation_delta, dt)

            # 7. Oscillate phase
            core.oscillate(dt)

        # 8. Update topology (edges + higher-order simplices)
        self.update_topology()

        # 9. Record energy
        _, components = self.total_energy()
        self.energy_history.append(components)

        return components

    # ------------------------------------------------------------------
    # Topology maintenance (edges + higher-order simplices)
    # ------------------------------------------------------------------

    def update_topology(self) -> None:
        """
        Maintain the simplicial complex:
        - 1-simplices (edges): connect/disconnect by distance threshold
        - 2-simplices (triangles): form when all 3 vertices of a triangle
          are mutually within ``triangle_threshold`` and have positive
          mutual compatibility — representing stable concept triads
        """
        # Rebuild spatial hash for current positions
        self.spatial.rebuild(self.cores)

        # --- 1-simplices (edges) ---
        edges_to_add = []
        edges_to_remove = []

        existing_edges = set(self.topology.simplices.get(1, set()))

        for core in self.cores:
            # Ensure vertex exists
            if core.id not in self.topology.vertices:
                self.topology.add_vertex(core.id, core.position,
                                         activation=core.activation)

            nearby = self.spatial.query(core, radius=self.edge_disconnect_threshold)
            for nbr in nearby:
                if nbr.id <= core.id:
                    continue  # avoid double processing
                edge = frozenset([core.id, nbr.id])
                d = np.linalg.norm(core.position - nbr.position)

                if d < self.edge_connect_threshold and edge not in existing_edges:
                    edges_to_add.append((core.id, nbr.id))
                elif d > self.edge_disconnect_threshold and edge in existing_edges:
                    edges_to_remove.append((core.id, nbr.id))

        for e in edges_to_add:
            if e[0] not in self.topology.vertices:
                c = self._core_map[e[0]]
                self.topology.add_vertex(e[0], c.position, activation=c.activation)
            if e[1] not in self.topology.vertices:
                c = self._core_map[e[1]]
                self.topology.add_vertex(e[1], c.position, activation=c.activation)
            self.topology.add_simplex(e)

        for e in edges_to_remove:
            self.topology.remove_simplex(e)

        # --- 2-simplices (triangles) ---
        # Check all triples of mutually connected vertices
        triangles_to_add = []
        current_edges = self.topology.simplices.get(1, set())

        for core in self.cores:
            nbrs = self._get_neighbors(core)
            nbr_ids = {n.id for n in nbrs}

            for i, n1 in enumerate(nbrs):
                for n2 in nbrs[i+1:]:
                    # Check if n1 and n2 are also neighbors of each other
                    if n2.id not in nbr_ids:
                        continue
                    # All three edges must exist
                    e01 = frozenset([core.id, n1.id])
                    e02 = frozenset([core.id, n2.id])
                    e12 = frozenset([n1.id, n2.id])
                    if e01 in current_edges and e02 in current_edges and e12 in current_edges:
                        # Check mutual compatibility is positive (stable triad)
                        c01 = core.compatibility.get(n1.core_type, 0)
                        c02 = core.compatibility.get(n2.core_type, 0)
                        c12 = n1.compatibility.get(n2.core_type, 0)
                        if c01 > 0 and c02 > 0 and c12 > 0:
                            tri = frozenset([core.id, n1.id, n2.id])
                            existing_tris = self.topology.simplices.get(2, set())
                            if tri not in existing_tris:
                                triangles_to_add.append(tuple(tri))

        for tri in triangles_to_add:
            try:
                self.topology.add_simplex(tri)
            except Exception:
                pass

        # Sync vertex positions / activations
        for core in self.cores:
            if core.id in self.topology.vertices:
                self.topology.vertices[core.id]['position'] = core.position.copy()
                self.topology.vertices[core.id]['activation'] = core.activation

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def get_state(self) -> dict:
        """Serialize energy system state for visualization."""
        _, components = self.total_energy()
        return {
            'energy': components,
            'temperature': self.temperature,
            'damping': self.damping,
            'weights': {
                'alpha': self.alpha,
                'beta': self.beta,
                'gamma': self.gamma,
                'delta': self.delta,
            },
            'history_length': len(self.energy_history),
            'spatial_stats': self.spatial.stats,
        }
