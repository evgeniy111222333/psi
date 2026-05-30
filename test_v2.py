"""Full integration test for Paradigm Psi v2."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from psi.engine import PsiEngine, create_demo_engine
from psi.core import CoreType
from psi.cognition import CognitiveQuery

print("=" * 70)
print("  PARADIGM PSI v2 - Full Integration Test")
print("=" * 70)

# =====================================================
# 1. Basic engine creation
# =====================================================
print("\n[1] Creating demo engine (20 cores, 3D)...")
t0 = time.time()
engine = create_demo_engine(n_cores=20, dim=3)
print(f"    OK - {len(engine.cores)} cores in {time.time()-t0:.3f}s")
print(f"    Semantic field: {engine.semantic_field.get_state()['n_registered']} registered")

# =====================================================
# 2. Run simulation with spatial hash
# =====================================================
print("\n[2] Running 30 steps (with spatial hash)...")
t0 = time.time()
engine.run(n_steps=30)
elapsed = time.time() - t0
print(f"    OK - {engine.step_count} steps in {elapsed:.3f}s ({30/elapsed:.1f} steps/s)")

state = engine.get_full_state()
print(f"    Phase: {state['phase']['current']}")
print(f"    Energy: {state['energy']['total']:.2f}")
print(f"    Betti: {state['topology']['betti']}")
print(f"    Triangles: {state['topology']['n_triangles']}")
if 'euler_characteristic' in state['topology']:
    print(f"    Euler: {state['topology']['euler_characteristic']}")

# =====================================================
# 3. Semantic encoding
# =====================================================
print("\n[3] Testing semantic encoding...")
enc = engine.semantic_encoder
sim1 = enc.similarity("cat", "kitten")
sim2 = enc.similarity("cat", "ocean")
sim3 = enc.similarity("memory", "remember")
print(f"    cat <-> kitten:   {sim1:.3f}")
print(f"    cat <-> ocean:    {sim2:.3f}")
print(f"    memory <-> remember: {sim3:.3f}")
print(f"    (Higher = more similar, based on char n-grams)")

# =====================================================
# 4. Semantic query
# =====================================================
print("\n[4] Testing semantic query...")
activations = engine.query("reasoning")
n_activated = sum(1 for v in activations.values() if v > 0.1)
print(f"    Query 'reasoning': {n_activated} cores activated")

# =====================================================
# 5. Knowledge readout
# =====================================================
print("\n[5] Running 50 more steps + readout...")
engine.run(n_steps=50)
knowledge = engine.readout()
print(f"    Clusters: {len(knowledge['clusters'])}")
for i, cl in enumerate(knowledge['clusters'][:3]):
    print(f"      [{i}] {cl['concepts'][:5]} (coherence={cl['coherence']:.3f}, act={cl['activation']:.3f})")
print(f"    Associations: {len(knowledge['associations'])}")
for a in knowledge['associations'][:3]:
    print(f"      {a['from']} <-> {a['to']} (geo={a['geometric_strength']:.2f}, sem={a['semantic_similarity']:.2f})")
print(f"    Phase: {knowledge['phase']}")
print(f"    Regime: {knowledge['regime']}")

# =====================================================
# 6. Cognitive think (inject-heat-anneal-read cycle)
# =====================================================
print("\n[6] Testing cognitive think cycle...")
print("    Injecting: ['sun', 'star', 'moon', 'planet', 'earth', 'water', 'rain', 'cloud']")
t0 = time.time()
result = engine.think(['sun', 'star', 'moon', 'planet', 'earth', 'water', 'rain', 'cloud'])
elapsed = time.time() - t0
print(f"    Done in {elapsed:.1f}s, {result.n_steps} steps")
print(f"    Crystallised: {result.crystallised}")
print(f"    Betti: {result.betti_numbers}")
print(f"    Persistence entropy: {result.persistence_entropy:.3f}")
print(f"    Clusters found:")
for cl in result.clusters[:4]:
    print(f"      {cl['concepts'][:6]} (coherence={cl['coherence']:.3f})")
print(f"    Associations:")
for a in result.associations[:5]:
    print(f"      {a['from']} <-> {a['to']} (combined={a['combined_strength']:.3f})")

# =====================================================
# 7. Phase transition test
# =====================================================
print("\n[7] Testing phase transitions...")
phases_seen = set()
engine.run(n_steps=20)
phases_seen.add(engine.phase_detector.current_phase.value)

engine.inject_perturbation(energy=3.0)
engine.run(n_steps=30)
phases_seen.add(engine.phase_detector.current_phase.value)

engine.run(n_steps=100)
phases_seen.add(engine.phase_detector.current_phase.value)
print(f"    Phases observed: {phases_seen}")
print(f"    Susceptibility: {engine.phase_detector.susceptibility():.3f}")
print(f"    Specific heat: {engine.phase_detector.specific_heat(engine.phase_detector.current_temperature):.3f}")

# =====================================================
# 8. Temporal hierarchy
# =====================================================
print("\n[8] Temporal hierarchy state:")
temporal = engine.temporal.get_all_states()
for level in ['MICRO', 'MESO', 'MACRO', 'META', 'ULTRA']:
    info = temporal.get(level, {})
    proc = info.get('processed', {})
    proc_keys = list(proc.keys()) if proc else []
    print(f"    {level:6s}: steps={info.get('step_counter',0):4d}  processed={proc_keys}")
meta_info = temporal.get('_meta', {})
print(f"    Regime: {meta_info.get('regime', '?')}")
print(f"    Working memory: {meta_info.get('working_memory_size', 0)} entries")

# =====================================================
# 9. Performance benchmark
# =====================================================
print("\n[9] Performance benchmark (50 cores, 100 steps)...")
engine2 = create_demo_engine(n_cores=50, dim=3)
t0 = time.time()
engine2.run(n_steps=100)
elapsed = time.time() - t0
print(f"    50 cores x 100 steps: {elapsed:.2f}s ({100/elapsed:.1f} steps/s)")

# =====================================================
# 10. JSON serialization
# =====================================================
print("\n[10] JSON serialization...")
json_str = engine.to_json()
print(f"    JSON size: {len(json_str)} bytes")

print("\n" + "=" * 70)
print("  ALL TESTS PASSED!")
print("=" * 70)
