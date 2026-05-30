"""
semantic.py — Semantic Encoding for Paradigm Psi
==================================================

Gives *meaning* to cores.  Without external ML libraries, we use:

1. **Deterministic hash embeddings**: each word/label is mapped to a
   d-dimensional vector via a seeded hash function.  Similar words
   (sharing character n-grams) get similar vectors.

2. **Semantic distance**: cores carry semantic vectors; association
   strength blends geometric proximity with cosine similarity.

3. **Concept activation**: injecting a query string activates cores
   whose semantic vectors are close, enabling *query-driven*
   crystallisation.

4. **Knowledge encoding**: after crystallisation, the stable structure
   encodes relational knowledge that can be read out.

All numpy-only, no external dependencies.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict


class SemanticEncoder:
    """
    Maps text labels to d-dimensional semantic vectors using
    character n-gram hashing (similar to fastText's subword approach,
    but deterministic and dependency-free).

    Parameters
    ----------
    dim : int
        Embedding dimensionality (should match engine dim).
    ngram_range : tuple
        Range of character n-gram lengths to use.
    seed : int
        Random seed for reproducibility.
    """

    def __init__(self, dim: int = 3, ngram_range: Tuple[int, int] = (2, 4),
                 seed: int = 42):
        self.dim = dim
        self.ngram_range = ngram_range
        self.seed = seed
        self._rng = np.random.RandomState(seed)
        # Cache: string -> vector
        self._cache: Dict[str, np.ndarray] = {}
        # Hash table for n-gram -> random vector (lazily populated)
        self._ngram_vectors: Dict[str, np.ndarray] = {}

    def _get_ngram_vector(self, ngram: str) -> np.ndarray:
        """Get a deterministic random vector for a character n-gram."""
        if ngram not in self._ngram_vectors:
            # Use hash of the n-gram as seed for reproducibility
            h = hash(ngram) & 0xFFFFFFFF
            rng = np.random.RandomState(h % (2**31))
            self._ngram_vectors[ngram] = rng.randn(self.dim)
        return self._ngram_vectors[ngram]

    def _extract_ngrams(self, text: str) -> List[str]:
        """Extract character n-grams from text."""
        text = text.lower().strip()
        padded = f"<{text}>"
        ngrams = []
        for n in range(self.ngram_range[0], self.ngram_range[1] + 1):
            for i in range(len(padded) - n + 1):
                ngrams.append(padded[i:i+n])
        return ngrams

    def encode(self, text: str) -> np.ndarray:
        """
        Encode a text string into a d-dimensional semantic vector.

        The vector is the normalised sum of character n-gram vectors.
        Similar strings (sharing n-grams) will have similar vectors.
        """
        if text in self._cache:
            return self._cache[text].copy()

        ngrams = self._extract_ngrams(text)
        if not ngrams:
            vec = self._rng.randn(self.dim) * 0.1
        else:
            vec = np.zeros(self.dim)
            for ng in ngrams:
                vec += self._get_ngram_vector(ng)
            vec /= len(ngrams)

        # Normalise to unit sphere, then scale
        norm = np.linalg.norm(vec)
        if norm > 1e-10:
            vec = vec / norm * 3.0  # scale to typical position range

        self._cache[text] = vec
        return vec.copy()

    def similarity(self, text_a: str, text_b: str) -> float:
        """
        Cosine similarity between two text embeddings.
        Returns value in [-1, 1].
        """
        va = self.encode(text_a)
        vb = self.encode(text_b)
        na = np.linalg.norm(va)
        nb = np.linalg.norm(vb)
        if na < 1e-10 or nb < 1e-10:
            return 0.0
        return float(np.dot(va, vb) / (na * nb))

    def nearest(self, query: str, labels: List[str], top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Find the top-k most similar labels to a query.

        Returns
        -------
        list of (label, similarity) tuples, sorted by similarity descending.
        """
        q_vec = self.encode(query)
        q_norm = np.linalg.norm(q_vec)
        if q_norm < 1e-10:
            return []

        results = []
        for label in labels:
            l_vec = self.encode(label)
            l_norm = np.linalg.norm(l_vec)
            if l_norm < 1e-10:
                continue
            sim = float(np.dot(q_vec, l_vec) / (q_norm * l_norm))
            results.append((label, sim))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]


class SemanticField:
    """
    Bridges the semantic encoder with the core population.

    Manages:
    - Assigning semantic vectors to cores
    - Query-driven activation (spreading activation from semantic match)
    - Knowledge readout (extracting structured relations from stable topology)

    Parameters
    ----------
    encoder : SemanticEncoder
        The text-to-vector encoder.
    """

    def __init__(self, encoder: SemanticEncoder):
        self.encoder = encoder
        # core_id -> semantic label
        self._core_labels: Dict[int, str] = {}
        # core_id -> semantic vector (cached)
        self._core_vectors: Dict[int, np.ndarray] = {}
        # Query history
        self.query_history: List[dict] = []

    def register_core(self, core_id: int, label: str) -> np.ndarray:
        """
        Register a core with a semantic label and compute its vector.

        Returns the semantic vector (which should be used as position).
        """
        self._core_labels[core_id] = label
        vec = self.encoder.encode(label)
        self._core_vectors[core_id] = vec
        return vec

    def get_label(self, core_id: int) -> str:
        """Get the semantic label for a core."""
        return self._core_labels.get(core_id, f"core_{core_id}")

    def semantic_similarity(self, core_a_id: int, core_b_id: int) -> float:
        """
        Compute semantic similarity between two registered cores.
        """
        va = self._core_vectors.get(core_a_id)
        vb = self._core_vectors.get(core_b_id)
        if va is None or vb is None:
            return 0.0
        na, nb = np.linalg.norm(va), np.linalg.norm(vb)
        if na < 1e-10 or nb < 1e-10:
            return 0.0
        return float(np.dot(va, vb) / (na * nb))

    def query_activate(self, query: str, cores: list,
                       activation_strength: float = 0.8,
                       falloff: float = 2.0) -> Dict[int, float]:
        """
        Activate cores based on semantic proximity to a query string.

        Each core receives activation proportional to:
            a = strength * exp(-distance^2 / (2 * falloff^2))

        where distance = ||encode(query) - core_position||.

        Returns
        -------
        dict[int, float]
            Mapping from core_id to activation boost.
        """
        query_vec = self.encoder.encode(query)
        activations: Dict[int, float] = {}

        for core in cores:
            delta = query_vec - core.position
            dist_sq = float(np.dot(delta, delta))
            boost = activation_strength * np.exp(-dist_sq / (2 * falloff ** 2))
            activations[core.id] = float(boost)

            # Apply the boost
            core.activation = float(np.clip(
                core.activation + boost, 0.0, 1.0
            ))

        # Record query
        self.query_history.append({
            'query': query,
            'vector': query_vec.tolist(),
            'n_activated': sum(1 for v in activations.values() if v > 0.1),
            'max_activation': max(activations.values()) if activations else 0.0,
        })

        return activations

    def readout_clusters(self, cores: list, topology) -> List[dict]:
        """
        Extract structured knowledge from the current topology.

        Finds clusters of mutually connected, highly activated cores
        and returns them as 'knowledge units' — groups of related concepts.

        Returns
        -------
        list[dict]
            Each dict has:
            - 'concepts': list of semantic labels
            - 'coherence': average pairwise similarity
            - 'activation': mean activation
            - 'core_ids': list of core ids
        """
        components = topology.connected_components()
        clusters = []

        for component in components:
            if len(component) < 2:
                continue

            comp_cores = [c for c in cores if c.id in component]
            if not comp_cores:
                continue

            mean_act = np.mean([c.activation for c in comp_cores])
            if mean_act < 0.15:
                continue  # skip inactive clusters

            labels = [self.get_label(c.id) for c in comp_cores]

            # Compute coherence: average semantic similarity within cluster
            sims = []
            for i, c1 in enumerate(comp_cores):
                for c2 in comp_cores[i+1:]:
                    sims.append(self.semantic_similarity(c1.id, c2.id))
            coherence = float(np.mean(sims)) if sims else 0.0

            clusters.append({
                'concepts': labels,
                'coherence': coherence,
                'activation': float(mean_act),
                'core_ids': [c.id for c in comp_cores],
                'size': len(comp_cores),
            })

        # Sort by coherence * activation (most meaningful first)
        clusters.sort(key=lambda c: c['coherence'] * c['activation'], reverse=True)
        return clusters

    def readout_associations(self, cores: list, topology) -> List[dict]:
        """
        Extract pairwise associations from topology edges.

        Returns
        -------
        list[dict]
            Each dict has:
            - 'from': label_a, 'to': label_b
            - 'geometric_strength': 1/path_length
            - 'semantic_similarity': cosine similarity
            - 'combined_strength': blend of both
        """
        associations = []
        seen = set()

        for vid, nbrs in topology._adjacency.items():
            for nbr_id in nbrs:
                pair = (min(vid, nbr_id), max(vid, nbr_id))
                if pair in seen:
                    continue
                seen.add(pair)

                geo = topology.association_strength(vid, nbr_id)
                sem = self.semantic_similarity(vid, nbr_id)
                combined = 0.6 * geo + 0.4 * sem

                associations.append({
                    'from': self.get_label(vid),
                    'to': self.get_label(nbr_id),
                    'geometric_strength': geo,
                    'semantic_similarity': sem,
                    'combined_strength': combined,
                })

        associations.sort(key=lambda a: a['combined_strength'], reverse=True)
        return associations

    def get_state(self) -> dict:
        """Serialize semantic field state."""
        return {
            'n_registered': len(self._core_labels),
            'labels': dict(self._core_labels),
            'recent_queries': self.query_history[-10:],
        }
