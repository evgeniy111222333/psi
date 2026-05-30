"""
spatial.py — Spatial Hash Grid for O(1) Neighbor Queries
=========================================================

Divides d-dimensional space into a uniform grid of cells.  Each cell
is a bucket holding references to cores whose positions fall inside it.

Querying neighbors of a core only inspects the 3^d adjacent cells,
giving **O(k)** amortized lookup where k = actual neighbors, versus
O(n) brute-force scanning.

Usage
-----
    grid = SpatialHash(cell_size=3.0)
    grid.rebuild(cores)               # call once per step
    neighbors = grid.query(core)      # O(k) per query
"""

import numpy as np
from typing import List, Tuple, Dict
from collections import defaultdict


class SpatialHash:
    """
    Uniform-grid spatial hash for fast neighbor queries.

    Parameters
    ----------
    cell_size : float
        Side length of each grid cell.  Should be >= max field_radius
        among all cores for correct results.  If smaller, the query
        automatically checks a wider neighbourhood of cells.
    """

    def __init__(self, cell_size: float = 3.0):
        self.cell_size = cell_size
        self._inv_cell = 1.0 / cell_size
        self._grid: Dict[tuple, list] = defaultdict(list)
        self._core_cells: Dict[int, tuple] = {}   # core_id → cell key

    def _cell_key(self, position: np.ndarray) -> tuple:
        """Map a position to its cell key (integer tuple)."""
        return tuple((position * self._inv_cell).astype(int))

    def rebuild(self, cores: list) -> None:
        """
        Rebuild the entire grid from scratch.

        Call this once per simulation step **after** positions have been
        updated.  Cost: O(n).
        """
        self._grid.clear()
        self._core_cells.clear()
        for core in cores:
            key = self._cell_key(core.position)
            self._grid[key].append(core)
            self._core_cells[core.id] = key

    def _neighbor_cell_offsets(self, dim: int) -> List[tuple]:
        """
        Generate all 3^d offset tuples for adjacent cells.

        For dim=3 this is 27 offsets: (-1,-1,-1), (-1,-1,0), ... (1,1,1).
        Cached after first call for each dimensionality.
        """
        if not hasattr(self, '_offset_cache'):
            self._offset_cache = {}
        if dim in self._offset_cache:
            return self._offset_cache[dim]

        from itertools import product
        offsets = list(product([-1, 0, 1], repeat=dim))
        self._offset_cache[dim] = offsets
        return offsets

    def query(self, core, radius: float = None) -> list:
        """
        Find all cores within ``radius`` of ``core``.

        Parameters
        ----------
        core : ContractualCore
            The query core.
        radius : float or None
            Search radius.  Defaults to ``core.field_radius``.

        Returns
        -------
        list[ContractualCore]
            Neighbors within the radius (excludes the query core itself).
        """
        if radius is None:
            radius = core.field_radius

        r_sq = radius * radius
        pos = core.position
        dim = len(pos)
        base_key = self._cell_key(pos)

        # How many cells to check in each direction
        cell_reach = max(1, int(np.ceil(radius * self._inv_cell)))

        neighbors = []

        if cell_reach == 1:
            # Standard case: check 3^d adjacent cells
            for offset in self._neighbor_cell_offsets(dim):
                key = tuple(base_key[i] + offset[i] for i in range(dim))
                for other in self._grid.get(key, []):
                    if other.id == core.id:
                        continue
                    delta = pos - other.position
                    if np.dot(delta, delta) <= r_sq:
                        neighbors.append(other)
        else:
            # Large radius: check (2*cell_reach+1)^d cells
            from itertools import product
            offsets = product(range(-cell_reach, cell_reach + 1), repeat=dim)
            for offset in offsets:
                key = tuple(base_key[i] + offset[i] for i in range(dim))
                for other in self._grid.get(key, []):
                    if other.id == core.id:
                        continue
                    delta = pos - other.position
                    if np.dot(delta, delta) <= r_sq:
                        neighbors.append(other)

        return neighbors

    def query_radius(self, position: np.ndarray, radius: float) -> list:
        """
        Find all cores within ``radius`` of an arbitrary ``position``.

        Unlike :meth:`query`, this does not exclude any core by ID.
        """
        r_sq = radius * radius
        dim = len(position)
        base_key = self._cell_key(position)
        cell_reach = max(1, int(np.ceil(radius * self._inv_cell)))

        results = []
        from itertools import product
        offsets = product(range(-cell_reach, cell_reach + 1), repeat=dim)
        for offset in offsets:
            key = tuple(base_key[i] + offset[i] for i in range(dim))
            for core in self._grid.get(key, []):
                delta = position - core.position
                if np.dot(delta, delta) <= r_sq:
                    results.append(core)
        return results

    @property
    def n_occupied_cells(self) -> int:
        """Number of non-empty cells in the grid."""
        return len(self._grid)

    @property
    def stats(self) -> dict:
        """Grid statistics for debugging."""
        counts = [len(v) for v in self._grid.values()]
        return {
            'n_cells': len(self._grid),
            'total_cores': sum(counts),
            'max_per_cell': max(counts) if counts else 0,
            'avg_per_cell': np.mean(counts) if counts else 0,
        }
