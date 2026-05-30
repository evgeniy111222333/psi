"""
topology.py — Simplicial Complex for Paradigm Ψ
=================================================

Implements a simplicial complex data structure supporting:
- Vertex / simplex addition and removal
- BFS shortest path and association strength
- Boundary matrix computation (∂_k)
- Betti number computation via rank of boundary matrices
- Spreading activation with exponential decay
- Connected component detection

All linear algebra operations use numpy for performance.
"""

import numpy as np
from collections import defaultdict, deque
from typing import Set, Tuple, List, Dict, Optional, FrozenSet
from itertools import combinations


class SimplicialComplex:
    """
    A simplicial complex over a set of vertices embedded in R^d.

    Vertices carry attributes (position, label, activation).
    Simplices of any dimension can be added; all sub-faces are
    inserted automatically to maintain the simplicial property.
    """

    def __init__(self):
        # vertex id → {position: np.ndarray, label: str, activation: float}
        self.vertices: Dict[int, dict] = {}
        # dimension → set of simplices (each simplex is a frozenset of vertex ids)
        self.simplices: Dict[int, Set[FrozenSet[int]]] = defaultdict(set)
        # adjacency list derived from 1-simplices
        self._adjacency: Dict[int, Set[int]] = defaultdict(set)

    # ------------------------------------------------------------------
    # Vertex operations
    # ------------------------------------------------------------------

    def add_vertex(self, vid: int, position: np.ndarray,
                   label: str = '', activation: float = 0.0) -> None:
        """Add a vertex with a d-dimensional position vector."""
        position = np.asarray(position, dtype=np.float64)
        self.vertices[vid] = {
            'position': position,
            'label': label,
            'activation': activation,
        }
        # A vertex is a 0-simplex
        self.simplices[0].add(frozenset([vid]))
        # Ensure adjacency entry exists
        if vid not in self._adjacency:
            self._adjacency[vid] = set()

    def remove_vertex(self, vid: int) -> None:
        """Remove a vertex and every simplex that contains it."""
        if vid not in self.vertices:
            return

        # Remove all simplices containing this vertex (iterate dims high→low)
        dims_to_check = sorted(self.simplices.keys(), reverse=True)
        for dim in dims_to_check:
            to_remove = {s for s in self.simplices[dim] if vid in s}
            for s in to_remove:
                self._remove_simplex_internal(s, dim)

        # Remove adjacency
        for nbr in list(self._adjacency.get(vid, [])):
            self._adjacency[nbr].discard(vid)
        self._adjacency.pop(vid, None)

        # Remove vertex record
        self.vertices.pop(vid, None)

    # ------------------------------------------------------------------
    # Simplex operations
    # ------------------------------------------------------------------

    def add_simplex(self, vertices: tuple) -> None:
        """
        Add a k-simplex (given as a tuple of vertex ids) and all of its faces.

        For example, add_simplex((0,1,2)) adds the triangle {0,1,2} plus edges
        {0,1}, {0,2}, {1,2} plus vertices {0}, {1}, {2} if not already present.
        """
        vset = frozenset(vertices)
        k = len(vset) - 1  # dimension

        if k < 0:
            return

        # Ensure all vertices exist (auto-create with zero position if missing)
        for v in vset:
            if v not in self.vertices:
                self.add_vertex(v, position=np.zeros(3), label='', activation=0.0)

        # Add this simplex
        self.simplices[k].add(vset)

        # Recursively add all proper faces
        if k >= 1:
            for face_size in range(k, 0, -1):
                for face in combinations(vset, face_size):
                    fface = frozenset(face)
                    self.simplices[face_size - 1].add(fface)

            # Update adjacency from all 1-simplices (edges) that are faces
            for edge in combinations(vset, 2):
                a, b = edge
                self._adjacency[a].add(b)
                self._adjacency[b].add(a)

    def _remove_simplex_internal(self, simplex: FrozenSet[int], dim: int) -> None:
        """Remove a single simplex (without cascading to faces)."""
        self.simplices[dim].discard(simplex)
        if dim == 1:
            verts = list(simplex)
            if len(verts) == 2:
                a, b = verts
                self._adjacency[a].discard(b)
                self._adjacency[b].discard(a)

    def remove_simplex(self, vertices: tuple) -> None:
        """Remove a simplex and all higher-dimensional co-faces containing it."""
        vset = frozenset(vertices)
        k = len(vset) - 1
        if k < 0:
            return

        # Remove all co-faces (higher-dim simplices containing this one)
        dims_to_check = sorted(self.simplices.keys(), reverse=True)
        for dim in dims_to_check:
            if dim < k:
                break
            to_remove = {s for s in self.simplices[dim] if vset.issubset(s)}
            for s in to_remove:
                self._remove_simplex_internal(s, dim)

    # ------------------------------------------------------------------
    # Graph queries
    # ------------------------------------------------------------------

    def neighbors(self, vid: int) -> Set[int]:
        """Return direct neighbors of *vid* via 1-simplices (edges)."""
        return set(self._adjacency.get(vid, set()))

    def shortest_path(self, source: int, target: int) -> List[int]:
        """BFS shortest path from *source* to *target*. Returns [] if disconnected."""
        if source not in self.vertices or target not in self.vertices:
            return []
        if source == target:
            return [source]

        visited = {source}
        queue: deque = deque()
        queue.append((source, [source]))

        while queue:
            current, path = queue.popleft()
            for nbr in self._adjacency.get(current, set()):
                if nbr == target:
                    return path + [nbr]
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append((nbr, path + [nbr]))
        return []

    def association_strength(self, source: int, target: int) -> float:
        """
        Association strength = 1 / path_length.
        Returns 0.0 if the vertices are disconnected or identical-but-isolated.
        """
        if source == target:
            return 1.0
        path = self.shortest_path(source, target)
        if not path:
            return 0.0
        return 1.0 / (len(path) - 1)

    # ------------------------------------------------------------------
    # Algebraic topology
    # ------------------------------------------------------------------

    def boundary_matrix(self, k: int) -> np.ndarray:
        """
        Compute the k-th boundary matrix ∂_k mapping k-chains to (k-1)-chains.

        Returns a matrix of shape (n_{k-1}, n_k) with entries in {-1, 0, +1}.
        If there are no k-simplices or no (k-1)-simplices, returns an empty array.
        """
        if k <= 0:
            return np.array([]).reshape(0, 0)

        k_simplices = sorted(self.simplices.get(k, set()), key=lambda s: sorted(s))
        km1_simplices = sorted(self.simplices.get(k - 1, set()), key=lambda s: sorted(s))

        n_rows = len(km1_simplices)
        n_cols = len(k_simplices)

        if n_rows == 0 or n_cols == 0:
            return np.zeros((max(n_rows, 1), max(n_cols, 1)), dtype=np.float64)

        # Index lookup for (k-1)-simplices
        km1_index = {s: i for i, s in enumerate(km1_simplices)}

        matrix = np.zeros((n_rows, n_cols), dtype=np.float64)

        for j, sigma in enumerate(k_simplices):
            sorted_verts = sorted(sigma)
            for face_idx in range(len(sorted_verts)):
                # Remove the face_idx-th vertex to get a (k-1)-face
                face = frozenset(sorted_verts[:face_idx] + sorted_verts[face_idx + 1:])
                if face in km1_index:
                    sign = (-1) ** face_idx
                    matrix[km1_index[face], j] = sign

        return matrix

    def betti_numbers(self, max_dim: int = 2) -> List[int]:
        """
        Compute Betti numbers β_0, β_1, …, β_{max_dim}.

        β_k = dim(ker(∂_k)) − dim(im(∂_{k+1}))
            = (n_k − rank(∂_k)) − rank(∂_{k+1})

        Uses np.linalg.matrix_rank for numerical rank computation.
        """
        betti = []
        for k in range(max_dim + 1):
            n_k = len(self.simplices.get(k, set()))

            # rank of ∂_k
            bk = self.boundary_matrix(k)
            rank_dk = int(np.linalg.matrix_rank(bk)) if bk.size > 0 else 0

            # rank of ∂_{k+1}
            bk1 = self.boundary_matrix(k + 1)
            rank_dk1 = int(np.linalg.matrix_rank(bk1)) if bk1.size > 0 else 0

            # dim(ker(∂_k)) = n_k - rank(∂_k)
            dim_ker = n_k - rank_dk
            # β_k = dim(ker(∂_k)) - dim(im(∂_{k+1}))
            beta_k = max(dim_ker - rank_dk1, 0)
            betti.append(beta_k)

        return betti

    # ------------------------------------------------------------------
    # Spreading activation
    # ------------------------------------------------------------------

    def spreading_activation(self, source_vid: int, initial_energy: float = 1.0,
                             decay: float = 0.8, steps: int = 5) -> Dict[int, float]:
        """
        BFS spreading activation from *source_vid*.

        Energy decays by factor *decay* at each hop.
        Returns {vertex_id: accumulated_energy}.
        """
        if source_vid not in self.vertices:
            return {}

        activation: Dict[int, float] = defaultdict(float)
        activation[source_vid] = initial_energy

        frontier = {source_vid}
        current_energy = initial_energy

        for _ in range(steps):
            if not frontier:
                break
            current_energy *= decay
            next_frontier: set = set()
            for vid in frontier:
                for nbr in self._adjacency.get(vid, set()):
                    if nbr not in activation or activation[nbr] < current_energy:
                        activation[nbr] = max(activation.get(nbr, 0.0), current_energy)
                        next_frontier.add(nbr)
            frontier = next_frontier

        return dict(activation)

    # ------------------------------------------------------------------
    # Connected components
    # ------------------------------------------------------------------

    def connected_components(self) -> List[Set[int]]:
        """Find all connected components using BFS."""
        visited: Set[int] = set()
        components: List[Set[int]] = []

        for vid in self.vertices:
            if vid in visited:
                continue
            component: Set[int] = set()
            queue: deque = deque([vid])
            while queue:
                current = queue.popleft()
                if current in visited:
                    continue
                visited.add(current)
                component.add(current)
                for nbr in self._adjacency.get(current, set()):
                    if nbr not in visited:
                        queue.append(nbr)
            components.append(component)

        return components

    # ------------------------------------------------------------------
    # Persistent Homology
    # ------------------------------------------------------------------

    def persistence_diagram(self, thresholds: Optional[List[float]] = None,
                            max_dim: int = 1) -> Dict[int, List[Tuple[float, float]]]:
        """
        Compute a persistence diagram via a Vietoris-Rips filtration.

        For each threshold epsilon in ``thresholds``, build the Rips complex
        at that scale (add edges between vertices closer than epsilon,
        then triangles from complete sub-graphs).  Track the birth and death
        of each Betti number across scales.

        Parameters
        ----------
        thresholds : list[float] or None
            Distance thresholds (ascending).  If None, auto-generated from
            pairwise distances.
        max_dim : int
            Maximum homological dimension to track (default 1 = loops).

        Returns
        -------
        dict[int, list[tuple[float, float]]]
            Mapping from dimension k -> list of (birth, death) pairs.
            Features that never die get death = infinity.
        """
        vids = sorted(self.vertices.keys())
        n = len(vids)
        if n < 2:
            return {k: [] for k in range(max_dim + 1)}

        # Compute pairwise distances
        positions = np.array([self.vertices[v]['position'] for v in vids])
        # Distance matrix
        diffs = positions[:, None, :] - positions[None, :, :]
        dist_matrix = np.sqrt(np.sum(diffs ** 2, axis=-1))

        # Auto-generate thresholds from distance distribution
        if thresholds is None:
            unique_dists = np.unique(dist_matrix[np.triu_indices(n, k=1)])
            if len(unique_dists) > 30:
                thresholds = np.linspace(unique_dists.min(), unique_dists.max(), 20).tolist()
            else:
                thresholds = unique_dists.tolist()

        # Track Betti at each scale
        betti_sequence: List[Tuple[float, List[int]]] = []

        for eps in thresholds:
            # Build temporary Rips complex at scale eps
            temp = SimplicialComplex()
            for v in vids:
                temp.add_vertex(v, self.vertices[v]['position'],
                                activation=self.vertices[v].get('activation', 0))

            # Add edges
            for i in range(n):
                for j in range(i + 1, n):
                    if dist_matrix[i, j] <= eps:
                        temp.add_simplex((vids[i], vids[j]))

            # Add triangles (only if max_dim >= 1)
            if max_dim >= 1:
                for i in range(n):
                    for j in range(i + 1, n):
                        if dist_matrix[i, j] > eps:
                            continue
                        for k_idx in range(j + 1, n):
                            if (dist_matrix[i, k_idx] <= eps and
                                    dist_matrix[j, k_idx] <= eps):
                                temp.add_simplex((vids[i], vids[j], vids[k_idx]))

            betti = temp.betti_numbers(max_dim=max_dim)
            betti_sequence.append((eps, betti))

        # Extract birth/death from Betti sequence
        persistence: Dict[int, List[Tuple[float, float]]] = {
            k: [] for k in range(max_dim + 1)
        }

        for k in range(max_dim + 1):
            # Track active features
            prev_count = 0
            active_births: List[float] = []

            for eps, betti in betti_sequence:
                count = betti[k] if k < len(betti) else 0

                if count > prev_count:
                    # New features born
                    for _ in range(count - prev_count):
                        active_births.append(eps)
                elif count < prev_count:
                    # Features died
                    for _ in range(prev_count - count):
                        if active_births:
                            birth = active_births.pop(0)
                            persistence[k].append((birth, eps))

                prev_count = count

            # Features still alive get death = inf
            for birth in active_births:
                persistence[k].append((birth, float('inf')))

        return persistence

    def persistence_entropy(self, max_dim: int = 1) -> float:
        """
        Persistence entropy: a single scalar measuring topological complexity.

        H = -Sum_i (l_i / L) * log(l_i / L)

        where l_i = death_i - birth_i is the lifetime of feature i,
        and L = Sum l_i.  High entropy = many features of similar lifetime.
        Low entropy = one dominant feature.
        """
        diag = self.persistence_diagram(max_dim=max_dim)
        lifetimes = []
        for k in range(max_dim + 1):
            for birth, death in diag[k]:
                if death == float('inf'):
                    continue  # skip infinite features
                life = death - birth
                if life > 1e-10:
                    lifetimes.append(life)

        if not lifetimes:
            return 0.0

        L = sum(lifetimes)
        if L < 1e-10:
            return 0.0

        entropy = 0.0
        for l in lifetimes:
            p = l / L
            entropy -= p * np.log(p + 1e-30)

        return float(entropy)

    def euler_characteristic(self, max_dim: int = 3) -> int:
        """
        Compute the Euler characteristic: chi = Sum_k (-1)^k * n_k

        where n_k is the number of k-simplices.
        """
        chi = 0
        for k in range(max_dim + 1):
            n_k = len(self.simplices.get(k, set()))
            chi += ((-1) ** k) * n_k
        return chi

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def get_state(self) -> dict:
        """Serialize the full state for visualization / JSON export."""
        vertices_out = {}
        for vid, attrs in self.vertices.items():
            vertices_out[vid] = {
                'position': attrs['position'].tolist(),
                'label': attrs['label'],
                'activation': attrs['activation'],
            }

        simplices_out: Dict[int, list] = {}
        for dim, sset in self.simplices.items():
            simplices_out[dim] = [sorted(list(s)) for s in sset]

        edges = []
        seen_edges: set = set()
        for a, nbrs in self._adjacency.items():
            for b in nbrs:
                edge_key = (min(a, b), max(a, b))
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    edges.append(list(edge_key))

        return {
            'vertices': vertices_out,
            'simplices': simplices_out,
            'edges': edges,
            'n_vertices': len(self.vertices),
            'n_edges': len(edges),
            'n_triangles': len(self.simplices.get(2, set())),
            'euler_characteristic': self.euler_characteristic(),
        }

