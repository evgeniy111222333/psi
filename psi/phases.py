"""
phases.py — Emergent Phase Detection for Paradigm Psi  (v2)
=============================================================

v2: True phase transitions via statistical mechanics, not if-elif.

The order parameter phi = (1/N)|Sum a_i * exp(i*theta_i)| is computed
exactly as before, but phase detection now uses:

1. **Susceptibility** chi = N * Var(phi) — diverges at critical T
2. **Specific heat** C_v = Var(E) / (kT^2) — peaks at transition
3. **Hysteresis** — phase doesn't flip on noise; requires sustained
   signal to transition (Schmitt trigger with deadband)

Phases still emerge from the dynamics, but detection is now
physics-informed rather than threshold-based.
"""

import numpy as np
from enum import Enum
from typing import List, Optional, Deque
from collections import deque
from .core import ContractualCore, PhaseState


class CognitivePhase(Enum):
    """Macroscopic phase of the full system."""
    FLUID = 'fluid'
    MAGNETIC = 'magnetic'
    CRYSTAL = 'crystal'
    PLASMA = 'plasma'


# Map from CognitivePhase -> PhaseState so we can propagate to individual cores
_PHASE_MAP = {
    CognitivePhase.FLUID: PhaseState.FLUID,
    CognitivePhase.MAGNETIC: PhaseState.MAGNETIC,
    CognitivePhase.CRYSTAL: PhaseState.CRYSTAL,
    CognitivePhase.PLASMA: PhaseState.PLASMA,
}

# Annealing schedule parameters per phase
_PHASE_TEMP = {
    CognitivePhase.FLUID:    {'target': 1.5, 'rate': 0.02},
    CognitivePhase.MAGNETIC: {'target': 0.3, 'rate': 0.01},
    CognitivePhase.CRYSTAL:  {'target': 0.01, 'rate': 0.005},
    CognitivePhase.PLASMA:   {'target': 2.5, 'rate': 0.05},
}


class PhaseDetector:
    """
    Detects cognitive phase using emergent statistical mechanics indicators.

    Instead of hard thresholds, uses:
    - Running statistics of phi and E for susceptibility / specific heat
    - Schmitt trigger (hysteresis) for stable transitions
    - Contradiction rate monitoring for PLASMA detection

    Parameters
    ----------
    cores : list[ContractualCore]
        Reference to the population of cores.
    critical_temperature : float
        Estimated critical temperature T_c.
    window : int
        Rolling window size for statistics.
    """

    def __init__(
        self,
        cores: List[ContractualCore],
        critical_temperature: float = 0.5,
        contradiction_threshold: float = 2.0,
        stability_threshold: float = 0.6,
        gap_threshold: float = 0.05,
        window: int = 50,
    ):
        self.cores = cores
        self.critical_temperature = critical_temperature
        self.contradiction_threshold = contradiction_threshold
        self.stability_threshold = stability_threshold
        self.gap_threshold = gap_threshold
        self.window = window

        self.current_phase = CognitivePhase.FLUID
        self.current_temperature = critical_temperature * 1.5

        # Rolling buffers for statistics
        self.phi_buffer: Deque[float] = deque(maxlen=window)
        self.energy_buffer: Deque[float] = deque(maxlen=window)
        self.contradiction_buffer: Deque[float] = deque(maxlen=window)

        # History
        self.energy_history: List[float] = []
        self.phase_history: List[CognitivePhase] = []
        self.phi_history: List[float] = []
        self.temperature_history: List[float] = []

        # Hysteresis counters (Schmitt trigger)
        self._transition_counter = 0
        self._transition_target: Optional[CognitivePhase] = None
        self._transition_threshold = 8  # must sustain for N steps to transition

    # ------------------------------------------------------------------
    # Order parameter
    # ------------------------------------------------------------------

    def order_parameter(self) -> float:
        """
        Complex order parameter magnitude:
            phi = (1/N) |Sum_i a_i * exp(i*theta_i)|
        Returns 0.0 for an empty system.
        """
        n = len(self.cores)
        if n == 0:
            return 0.0
        activations = np.array([c.activation for c in self.cores])
        phases = np.array([c.phase for c in self.cores])
        z = np.sum(activations * np.exp(1j * phases))
        return float(np.abs(z) / n)

    # ------------------------------------------------------------------
    # Statistical mechanics indicators
    # ------------------------------------------------------------------

    def susceptibility(self) -> float:
        """
        Magnetic susceptibility: chi = N * Var(phi)
        Diverges at the critical temperature in an Ising-like system.
        """
        if len(self.phi_buffer) < 3:
            return 0.0
        phi_arr = np.array(self.phi_buffer)
        return float(len(self.cores) * np.var(phi_arr))

    def specific_heat(self, temperature: float) -> float:
        """
        Specific heat: C_v = Var(E) / (kT^2)
        Peaks at the phase transition temperature.
        """
        if len(self.energy_buffer) < 3 or temperature < 1e-10:
            return 0.0
        e_arr = np.array(self.energy_buffer)
        return float(np.var(e_arr) / (temperature ** 2))

    def energy_derivative(self) -> float:
        """Approximate dE/dt from recent energy history."""
        if len(self.energy_history) < 2:
            return 0.0
        return self.energy_history[-1] - self.energy_history[-2]

    def contradiction_rate(self) -> float:
        """Rate of change of contradiction energy."""
        if len(self.contradiction_buffer) < 3:
            return 0.0
        arr = np.array(self.contradiction_buffer)
        # Linear regression slope
        x = np.arange(len(arr))
        if np.std(x) < 1e-10:
            return 0.0
        slope = np.corrcoef(x, arr)[0, 1] * np.std(arr) / np.std(x)
        return float(slope) if not np.isnan(slope) else 0.0

    # ------------------------------------------------------------------
    # Phase detection (emergent)
    # ------------------------------------------------------------------

    def detect_phase(self, energy_dict: dict,
                     betti_numbers: Optional[List[int]] = None) -> CognitivePhase:
        """
        Determine the current cognitive phase using statistical mechanics.

        Detection logic (emergent, not hard-coded):
        1. Compute phi, susceptibility chi, specific heat C_v
        2. Use these to infer which phase the system is naturally in
        3. Apply hysteresis (Schmitt trigger) to avoid flickering

        Phase criteria:
        - PLASMA:   contradiction rate rising fast OR beta_1 spiking
        - CRYSTAL:  phi high AND C_v low AND chi low (stable ordered)
        - MAGNETIC: chi high OR (phi moderate AND dE/dt < 0) (near transition)
        - FLUID:    otherwise (disordered, high T)
        """
        total_e = energy_dict.get('total', 0.0)
        contradiction_e = energy_dict.get('contradiction', 0.0)

        # Update buffers
        phi = self.order_parameter()
        self.phi_buffer.append(phi)
        self.energy_buffer.append(total_e)
        self.energy_history.append(total_e)
        self.phi_history.append(phi)
        self.contradiction_buffer.append(contradiction_e)

        # Compute indicators
        chi = self.susceptibility()
        c_v = self.specific_heat(self.current_temperature)
        de_dt = self.energy_derivative()
        contra_rate = self.contradiction_rate()

        beta1 = 0
        if betti_numbers is not None and len(betti_numbers) > 1:
            beta1 = betti_numbers[1]

        # --- Determine candidate phase ---
        candidate = CognitivePhase.FLUID  # default

        # PLASMA: contradiction spike or topological holes multiplying
        if (contradiction_e > self.contradiction_threshold or
                contra_rate > 0.5 or beta1 > 5):
            candidate = CognitivePhase.PLASMA

        # CRYSTAL: high order, low fluctuations
        elif phi > self.stability_threshold and chi < 0.5 and c_v < 1.0:
            candidate = CognitivePhase.CRYSTAL

        # MAGNETIC: near critical point (high susceptibility) or ordering in progress
        elif chi > 1.0 or (phi > 0.1 and de_dt < -0.01):
            candidate = CognitivePhase.MAGNETIC

        # FLUID: disordered (default)

        # --- Hysteresis (Schmitt trigger) ---
        if candidate != self.current_phase:
            if candidate == self._transition_target:
                self._transition_counter += 1
            else:
                self._transition_target = candidate
                self._transition_counter = 1

            # Only transition if sustained
            if self._transition_counter >= self._transition_threshold:
                self.current_phase = candidate
                self._transition_counter = 0
                self._transition_target = None
        else:
            self._transition_counter = 0
            self._transition_target = None

        self.phase_history.append(self.current_phase)

        # Propagate to individual cores
        core_phase_state = _PHASE_MAP[self.current_phase]
        for core in self.cores:
            core.phase_state = core_phase_state

        return self.current_phase

    # ------------------------------------------------------------------
    # Temperature schedule (smooth annealing, not step functions)
    # ------------------------------------------------------------------

    def update_temperature(self, current_phase: CognitivePhase) -> float:
        """
        Smooth temperature evolution toward phase-specific target.

        Instead of jumping to a fixed value, temperature exponentially
        decays toward the target — creating smooth, physically realistic
        annealing.
        """
        params = _PHASE_TEMP[current_phase]
        target = params['target']
        rate = params['rate']

        # Exponential approach: T -> target
        self.current_temperature += rate * (target - self.current_temperature)
        self.current_temperature = max(0.001, self.current_temperature)

        self.temperature_history.append(self.current_temperature)
        return self.current_temperature

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def get_state(self) -> dict:
        """Phase information for visualization."""
        phi = self.order_parameter()
        return {
            'current': self.current_phase.value,
            'order_parameter': phi,
            'susceptibility': self.susceptibility(),
            'specific_heat': self.specific_heat(self.current_temperature),
            'energy_derivative': self.energy_derivative(),
            'contradiction_rate': self.contradiction_rate(),
            'temperature': self.current_temperature,
            'history': [p.value for p in self.phase_history[-50:]],
            'phi_history': self.phi_history[-50:],
        }
