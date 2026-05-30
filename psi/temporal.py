"""
temporal.py — Multi-Scale Temporal Hierarchy for Paradigm Psi (v2)
====================================================================

v2: True multiplexing where each level processes DIFFERENT aspects:

    MICRO  (1 step)   — Raw signals, instantaneous forces
    MESO   (10 steps) — Short-term patterns, feature binding, WORKING MEMORY
    MACRO  (100 steps)— Mid-range structure, concept formation, PATTERN DETECTION
    META   (1000 st)  — Long-range context, PARAMETER MODULATION, belief formation
    ULTRA  (10000 st) — Architectural adaptation, LEARNING RATE control

Each level now has:
- EMA state (as before)
- Specific processing function (new)
- Anomaly detection (new)
- Cross-level feedback (enhanced)
"""

import numpy as np
from typing import Dict, List, Any, Optional
from enum import Enum
from collections import deque


class TemporalLevel(Enum):
    """Five temporal scales with their update periods (in simulation steps)."""
    MICRO = 1
    MESO = 10
    MACRO = 100
    META = 1000
    ULTRA = 10000


# Default time constants
_DEFAULT_TAU: Dict[TemporalLevel, float] = {
    TemporalLevel.MICRO: 2.0,
    TemporalLevel.MESO: 20.0,
    TemporalLevel.MACRO: 200.0,
    TemporalLevel.META: 2000.0,
    TemporalLevel.ULTRA: 20000.0,
}

# Natural oscillation frequencies (rad/step)
_LEVEL_FREQUENCIES: Dict[TemporalLevel, float] = {
    TemporalLevel.MICRO: 2.0 * np.pi / 5,
    TemporalLevel.MESO: 2.0 * np.pi / 50,
    TemporalLevel.MACRO: 2.0 * np.pi / 500,
    TemporalLevel.META: 2.0 * np.pi / 5000,
    TemporalLevel.ULTRA: 2.0 * np.pi / 50000,
}

BUFFER_MAX = 200


class TemporalHierarchy:
    """
    Multi-scale temporal integrator with true multiplexing.

    Each level processes different aspects of the signal:
    - MICRO:  Instantaneous change detection (derivative)
    - MESO:   Working memory (recent pattern buffer)
    - MACRO:  Trend detection (linear regression slope)
    - META:   Anomaly detection + parameter modulation
    - ULTRA:  Regime detection + architectural adaptation
    """

    def __init__(self):
        self.global_step: int = 0

        self.levels: Dict[TemporalLevel, dict] = {}
        for level in TemporalLevel:
            tau = _DEFAULT_TAU[level]
            self.levels[level] = {
                'tau': tau,
                'state': {},              # EMA state dict
                'buffer': deque(maxlen=BUFFER_MAX),
                'step_counter': 0,
                'frequency': _LEVEL_FREQUENCIES[level],
                # v2: Level-specific processing results
                'processed': {},
            }

        # Cross-level communication
        self._anomaly_flags: Dict[str, float] = {}
        self._working_memory: List[dict] = []
        self._detected_trends: Dict[str, float] = {}
        self._regime: str = 'exploring'  # exploring | settling | stable | disrupted

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def update(self, level_inputs: Dict[str, float], global_step: int) -> None:
        """
        Feed new values into the hierarchy. Each level does
        level-specific processing when its period fires.
        """
        self.global_step = global_step

        for level in TemporalLevel:
            info = self.levels[level]
            period = level.value

            if global_step % period != 0:
                continue

            info['step_counter'] += 1
            tau = info['tau']
            alpha = 1.0 / tau

            # EMA update
            state = info['state']
            for key, value in level_inputs.items():
                if key in state:
                    state[key] = (1.0 - alpha) * state[key] + alpha * value
                else:
                    state[key] = value

            # Buffer snapshot
            info['buffer'].append(dict(state))

            # Level-specific processing
            if level == TemporalLevel.MICRO:
                info['processed'] = self._process_micro(info, level_inputs)
            elif level == TemporalLevel.MESO:
                info['processed'] = self._process_meso(info)
            elif level == TemporalLevel.MACRO:
                info['processed'] = self._process_macro(info)
            elif level == TemporalLevel.META:
                info['processed'] = self._process_meta(info)
            elif level == TemporalLevel.ULTRA:
                info['processed'] = self._process_ultra(info)

    # ------------------------------------------------------------------
    # Level-specific processors
    # ------------------------------------------------------------------

    def _process_micro(self, info: dict, raw_inputs: dict) -> dict:
        """
        MICRO: Instantaneous change detection.
        Computes derivatives of each signal.
        """
        buf = info['buffer']
        derivatives = {}
        if len(buf) >= 2:
            prev = buf[-2]
            curr = buf[-1]
            for key in curr:
                if key in prev:
                    derivatives[key] = curr[key] - prev[key]
        return {'derivatives': derivatives}

    def _process_meso(self, info: dict) -> dict:
        """
        MESO: Working memory — detect recent patterns.
        Keeps track of energy/phi oscillation frequency.
        """
        buf = list(info['buffer'])
        if len(buf) < 5:
            return {'pattern': 'insufficient_data'}

        # Check if energy is oscillating (zero-crossings of derivative)
        energies = [b.get('total', 0) for b in buf[-20:]]
        if len(energies) < 4:
            return {'pattern': 'insufficient_data'}

        diffs = np.diff(energies)
        zero_crossings = np.sum(np.abs(np.diff(np.sign(diffs))) > 0)

        # Classify pattern
        if zero_crossings > len(diffs) * 0.4:
            pattern = 'oscillating'
        elif np.all(diffs < 0):
            pattern = 'monotone_decreasing'
        elif np.all(diffs > 0):
            pattern = 'monotone_increasing'
        else:
            pattern = 'irregular'

        # Store in working memory
        self._working_memory.append({
            'step': self.global_step,
            'pattern': pattern,
            'zero_crossings': int(zero_crossings),
        })
        if len(self._working_memory) > 50:
            self._working_memory = self._working_memory[-50:]

        return {
            'pattern': pattern,
            'zero_crossings': int(zero_crossings),
            'energy_mean': float(np.mean(energies)),
            'energy_std': float(np.std(energies)),
        }

    def _process_macro(self, info: dict) -> dict:
        """
        MACRO: Trend detection via linear regression.
        Detects whether key signals are trending up, down, or stable.
        """
        buf = list(info['buffer'])
        if len(buf) < 3:
            return {'trends': {}}

        trends = {}
        for key in ['total', 'tension', 'kinetic', 'order_parameter']:
            values = [b.get(key, 0) for b in buf[-20:]]
            if len(values) < 3:
                continue
            x = np.arange(len(values))
            # Simple linear fit slope
            x_mean = np.mean(x)
            y_mean = np.mean(values)
            var_x = np.var(x)
            if var_x < 1e-10:
                slope = 0.0
            else:
                slope = float(np.sum((x - x_mean) * (values - y_mean)) / (var_x * len(x)))

            trends[key] = {
                'slope': slope,
                'direction': 'up' if slope > 0.01 else ('down' if slope < -0.01 else 'stable'),
                'mean': float(y_mean),
            }

        self._detected_trends = {k: v['slope'] for k, v in trends.items()}
        return {'trends': trends}

    def _process_meta(self, info: dict) -> dict:
        """
        META: Anomaly detection + belief formation.
        Detects when signals deviate significantly from long-term average.
        """
        buf = list(info['buffer'])
        if len(buf) < 5:
            return {'anomalies': {}, 'beliefs': {}}

        anomalies = {}
        beliefs = {}
        for key in ['total', 'contradiction', 'kinetic']:
            values = [b.get(key, 0) for b in buf]
            if len(values) < 3:
                continue
            mean = np.mean(values)
            std = np.std(values)
            current = values[-1]

            # Z-score anomaly
            z = (current - mean) / (std + 1e-10)
            if abs(z) > 2.0:
                anomalies[key] = {
                    'z_score': float(z),
                    'current': float(current),
                    'expected': float(mean),
                }

            # Belief: long-term state
            if std < mean * 0.1:
                beliefs[key] = 'stable'
            elif values[-1] > values[0]:
                beliefs[key] = 'increasing'
            else:
                beliefs[key] = 'decreasing'

        self._anomaly_flags = {k: v['z_score'] for k, v in anomalies.items()}
        return {'anomalies': anomalies, 'beliefs': beliefs}

    def _process_ultra(self, info: dict) -> dict:
        """
        ULTRA: Regime detection.
        Classifies the overall system regime based on long-term statistics.
        """
        buf = list(info['buffer'])
        if len(buf) < 3:
            return {'regime': 'unknown'}

        # Energy trend
        energies = [b.get('total', 0) for b in buf]
        phi_values = [b.get('order_parameter', 0) for b in buf]

        e_trend = np.polyfit(range(len(energies)), energies, 1)[0] if len(energies) > 2 else 0
        phi_trend = np.polyfit(range(len(phi_values)), phi_values, 1)[0] if len(phi_values) > 2 else 0

        # Classify regime
        if phi_trend > 0.001 and e_trend < -0.001:
            regime = 'settling'      # ordering, energy dropping
        elif np.mean(phi_values[-3:]) > 0.5 and abs(e_trend) < 0.001:
            regime = 'stable'        # crystallised
        elif e_trend > 0.01:
            regime = 'disrupted'     # energy rising = perturbation
        else:
            regime = 'exploring'     # fluid exploration

        self._regime = regime
        return {
            'regime': regime,
            'energy_trend': float(e_trend),
            'phi_trend': float(phi_trend),
        }

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_level_state(self, level: TemporalLevel) -> dict:
        """Return the current EMA state dict for a level."""
        return dict(self.levels[level]['state'])

    def get_oscillation(self, level: TemporalLevel, t: int) -> float:
        """Natural oscillation: osc(t) = sin(omega * t)"""
        freq = self.levels[level]['frequency']
        return float(np.sin(freq * t))

    def get_working_memory(self) -> List[dict]:
        """Return recent working memory entries."""
        return self._working_memory[-10:]

    def get_regime(self) -> str:
        """Return current system regime."""
        return self._regime

    def get_feedback(self) -> dict:
        """
        Higher levels feed back modulation signals.
        Now uses actual processed data instead of arbitrary sigmoid mappings.
        """
        feedback: Dict[str, float] = {
            'temperature_mod': 1.0,
            'damping_mod': 1.0,
            'dt_mod': 1.0,
            'field_radius_mod': 1.0,
        }

        meta_proc = self.levels[TemporalLevel.META].get('processed', {})
        ultra_proc = self.levels[TemporalLevel.ULTRA].get('processed', {})
        meso_proc = self.levels[TemporalLevel.MESO].get('processed', {})

        # META: if anomaly detected, raise temperature to explore
        anomalies = meta_proc.get('anomalies', {})
        if anomalies:
            max_z = max(abs(v.get('z_score', 0)) for v in anomalies.values())
            feedback['temperature_mod'] = 1.0 + 0.3 * min(max_z, 3.0) / 3.0

        # META: if energy is believed stable, reduce damping for faster dynamics
        beliefs = meta_proc.get('beliefs', {})
        if beliefs.get('total') == 'stable':
            feedback['damping_mod'] = 0.9

        # ULTRA: regime-based adaptation
        regime = ultra_proc.get('regime', self._regime)
        if regime == 'stable':
            feedback['dt_mod'] = 1.2          # can take bigger steps when stable
            feedback['field_radius_mod'] = 0.9  # focus interactions
        elif regime == 'disrupted':
            feedback['temperature_mod'] *= 1.3   # more exploration
            feedback['damping_mod'] = 1.2        # more damping to absorb shock
        elif regime == 'settling':
            feedback['dt_mod'] = 0.9             # smaller steps for precision
            feedback['field_radius_mod'] = 1.1   # wider field to find connections

        # MESO: if oscillating, increase damping
        if meso_proc.get('pattern') == 'oscillating':
            feedback['damping_mod'] *= 1.15

        return feedback

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def get_all_states(self) -> dict:
        """All levels' states for visualization / JSON export."""
        out: Dict[str, dict] = {}
        for level in TemporalLevel:
            info = self.levels[level]
            out[level.name] = {
                'tau': info['tau'],
                'state': dict(info['state']),
                'step_counter': info['step_counter'],
                'buffer_length': len(info['buffer']),
                'oscillation': self.get_oscillation(level, self.global_step),
                'processed': info.get('processed', {}),
            }
        out['_meta'] = {
            'regime': self._regime,
            'anomaly_flags': self._anomaly_flags,
            'detected_trends': self._detected_trends,
            'working_memory_size': len(self._working_memory),
        }
        return out
