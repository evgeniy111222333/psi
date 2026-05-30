"""
cognition.py — Cognitive Input/Output for Paradigm Psi
========================================================

Defines what it means to *think* in the Psi paradigm:

INPUT:  A set of concepts (strings) with optional relations.
        The system injects them, raises temperature (FLUID/PLASMA),
        then anneals to find the minimum-energy configuration.

OUTPUT: The stable topology after crystallisation — clusters of
        associated concepts, discovered relations, Betti numbers
        indicating structural complexity.

The ``CognitiveProcessor`` orchestrates this think-anneal-read cycle.

Think protocol:
    1. INJECT:   Place concepts into semantic space
    2. HEAT:     Raise temperature -> FLUID/PLASMA (exploration)
    3. ANNEAL:   Slowly cool -> system crystallises
    4. READ:     Extract knowledge from stable topology
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field


@dataclass
class CognitiveQuery:
    """
    A cognitive query — a set of concepts to be processed.

    Parameters
    ----------
    concepts : list[str]
        Concept labels to inject.
    relations : list[tuple]
        Optional known relations: (concept_a, concept_b, strength).
        Positive strength = should associate, negative = should separate.
    question : str
        Optional natural-language question guiding the processing.
    """
    concepts: List[str] = field(default_factory=list)
    relations: List[Tuple[str, str, float]] = field(default_factory=list)
    question: str = ""


@dataclass
class CognitiveResult:
    """
    Result of cognitive processing — the system's 'answer'.

    Attributes
    ----------
    clusters : list[dict]
        Groups of associated concepts found during crystallisation.
    associations : list[dict]
        Pairwise concept associations with strength.
    phase_trajectory : list[str]
        Sequence of phases during processing.
    energy_trajectory : list[float]
        Energy over time during processing.
    betti_numbers : list[int]
        Final Betti numbers of the topology.
    euler_characteristic : int
        Euler characteristic of final topology.
    persistence_entropy : float
        Topological complexity measure.
    n_steps : int
        Total steps taken.
    crystallised : bool
        Whether the system reached CRYSTAL phase.
    """
    clusters: List[dict] = field(default_factory=list)
    associations: List[dict] = field(default_factory=list)
    phase_trajectory: List[str] = field(default_factory=list)
    energy_trajectory: List[float] = field(default_factory=list)
    betti_numbers: List[int] = field(default_factory=list)
    euler_characteristic: int = 0
    persistence_entropy: float = 0.0
    n_steps: int = 0
    crystallised: bool = False


class CognitiveProcessor:
    """
    Orchestrates the think-anneal-read cycle.

    Parameters
    ----------
    engine : PsiEngine
        Reference to the simulation engine (set via ``set_engine``).
    heat_temperature : float
        Temperature during heating phase.
    heat_steps : int
        Number of steps at high temperature.
    anneal_steps : int
        Number of steps for annealing (cooling).
    crystal_patience : int
        Stop annealing if CRYSTAL sustained for this many steps.
    max_steps : int
        Maximum total steps per query.
    """

    def __init__(
        self,
        heat_temperature: float = 3.0,
        heat_steps: int = 50,
        anneal_steps: int = 200,
        crystal_patience: int = 30,
        max_steps: int = 500,
    ):
        self.engine = None
        self.heat_temperature = heat_temperature
        self.heat_steps = heat_steps
        self.anneal_steps = anneal_steps
        self.crystal_patience = crystal_patience
        self.max_steps = max_steps

        # Processing history
        self.results_history: List[CognitiveResult] = []

    def set_engine(self, engine) -> None:
        """Attach to a PsiEngine instance."""
        self.engine = engine

    def process(self, query: CognitiveQuery,
                callback: Optional[Any] = None) -> CognitiveResult:
        """
        Execute a full cognitive processing cycle.

        Steps:
        1. INJECT concepts into the engine
        2. HEAT the system (exploration phase)
        3. ANNEAL slowly (crystallisation)
        4. READ the stable structure

        Parameters
        ----------
        query : CognitiveQuery
            The cognitive input.
        callback : callable or None
            Called with (step, state) after each step for visualization.

        Returns
        -------
        CognitiveResult
            The system's structured response.
        """
        assert self.engine is not None, "Call set_engine() first"

        result = CognitiveResult()
        phase_trajectory = []
        energy_trajectory = []

        # --- Phase 1: INJECT ---
        core_id_map: Dict[str, int] = {}
        for concept in query.concepts:
            # Use semantic encoder if available
            if hasattr(self.engine, 'semantic_field') and self.engine.semantic_field:
                position = self.engine.semantic_field.encoder.encode(concept)
            else:
                position = None

            core = self.engine.inject_concept(
                position=position,
                label=concept,
                activation=0.9,
            )
            core_id_map[concept] = core.id

            # Register with semantic field
            if hasattr(self.engine, 'semantic_field') and self.engine.semantic_field:
                self.engine.semantic_field.register_core(core.id, concept)

        # Apply known relations as compatibility overrides
        for concept_a, concept_b, strength in query.relations:
            id_a = core_id_map.get(concept_a)
            id_b = core_id_map.get(concept_b)
            if id_a is not None and id_b is not None:
                core_a = self.engine._core_map.get(id_a)
                core_b = self.engine._core_map.get(id_b)
                if core_a and core_b:
                    # Override compatibility for this specific pair
                    core_a.compatibility[core_b.core_type] = float(np.clip(strength, -1, 1))
                    core_b.compatibility[core_a.core_type] = float(np.clip(strength, -1, 1))

        # --- Phase 2: HEAT ---
        self.engine.energy_system.temperature = self.heat_temperature
        for step in range(self.heat_steps):
            state = self.engine.step()
            phase_trajectory.append(state['phase']['current'])
            energy_trajectory.append(state['energy']['total'])
            if callback:
                callback(step, state)

        # --- Phase 3: ANNEAL ---
        crystal_count = 0
        for step in range(self.anneal_steps):
            # Gradual cooling
            progress = step / max(self.anneal_steps, 1)
            target_temp = self.heat_temperature * (1.0 - progress) ** 2
            self.engine.energy_system.temperature = max(0.01, target_temp)

            state = self.engine.step()
            current_phase = state['phase']['current']
            phase_trajectory.append(current_phase)
            energy_trajectory.append(state['energy']['total'])

            if callback:
                callback(self.heat_steps + step, state)

            # Check for crystallisation
            if current_phase == 'crystal':
                crystal_count += 1
                if crystal_count >= self.crystal_patience:
                    break
            else:
                crystal_count = 0

            # Safety: max steps
            if self.heat_steps + step >= self.max_steps:
                break

        # --- Phase 4: READ ---
        result.n_steps = self.heat_steps + min(step + 1, self.anneal_steps)
        result.crystallised = crystal_count >= self.crystal_patience
        result.phase_trajectory = phase_trajectory
        result.energy_trajectory = energy_trajectory

        # Betti numbers
        try:
            result.betti_numbers = self.engine.topology.betti_numbers(max_dim=2)
        except Exception:
            result.betti_numbers = [len(self.engine.cores), 0, 0]

        # Euler characteristic
        try:
            result.euler_characteristic = self.engine.topology.euler_characteristic()
        except Exception:
            result.euler_characteristic = 0

        # Persistence entropy
        try:
            result.persistence_entropy = self.engine.topology.persistence_entropy(max_dim=1)
        except Exception:
            result.persistence_entropy = 0.0

        # Clusters and associations
        if hasattr(self.engine, 'semantic_field') and self.engine.semantic_field:
            result.clusters = self.engine.semantic_field.readout_clusters(
                self.engine.cores, self.engine.topology
            )
            result.associations = self.engine.semantic_field.readout_associations(
                self.engine.cores, self.engine.topology
            )

        self.results_history.append(result)
        return result

    def quick_query(self, concepts: List[str],
                    callback: Optional[Any] = None) -> CognitiveResult:
        """Convenience: process a simple list of concepts."""
        return self.process(CognitiveQuery(concepts=concepts), callback=callback)

    def get_state(self) -> dict:
        """Serialize processor state."""
        return {
            'n_processed': len(self.results_history),
            'last_result': {
                'crystallised': self.results_history[-1].crystallised,
                'n_clusters': len(self.results_history[-1].clusters),
                'n_steps': self.results_history[-1].n_steps,
            } if self.results_history else None,
        }
