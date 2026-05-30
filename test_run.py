"""Quick integration test for the full Paradigm Psi engine."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from psi.engine import PsiEngine, create_demo_engine
from psi.core import CoreType

print("=" * 70)
print("  PARADIGM PSI - Integration Test")
print("=" * 70)

# 1. Create engine
print("\n[1] Creating demo engine (15 cores, 3D)...")
t0 = time.time()
engine = create_demo_engine(n_cores=15, dim=3)
print(f"    OK - {len(engine.cores)} cores in {time.time()-t0:.3f}s")

# 2. Run simulation
print("\n[2] Running 20 simulation steps...")
t0 = time.time()
engine.run(n_steps=20)
elapsed = time.time() - t0
print(f"    OK - {engine.step_count} steps in {elapsed:.3f}s ({engine.step_count/elapsed:.1f} steps/s)")

# 3. Check state
print("\n[3] Checking full state...")
state = engine.get_full_state()
print(f"    Step:       {state['step']}")
print(f"    Phase:      {state['phase']['current']}")
print(f"    Order phi:  {state['phase']['order_parameter']:.4f}")
print(f"    Temperature:{state['phase']['temperature']:.4f}")
print(f"    Energy:")
e = state['energy']
print(f"      Total:        {e['total']:.4f}")
print(f"      Tension:      {e['tension']:.4f}")
print(f"      Uncertainty:  {e['uncertainty']:.4f}")
print(f"      Contradiction:{e['contradiction']:.4f}")
print(f"      Kinetic:      {e['kinetic']:.4f}")
print(f"    Topology:")
t = state['topology']
print(f"      Betti:  {t['betti']}")
print(f"      Verts:  {t['n_vertices']}")
print(f"      Edges:  {t['n_edges']}")
print(f"      Tri:    {t['n_triangles']}")
print(f"    Temporal levels: {list(state['temporal'].keys())}")
print(f"    Cores:    {len(state['cores'])}")
print(f"    Edges:    {len(state['edges'])}")

# 4. Inject concept
print("\n[4] Injecting new concept 'test_concept'...")
import numpy as np
engine.inject_concept(
    position=np.array([1.0, 1.0, 1.0]),
    label="test_concept",
    core_type=CoreType.RESONANCE,
    activation=0.9
)
print(f"    OK - Now {len(engine.cores)} cores")

# 5. Run more steps
print("\n[5] Running 30 more steps...")
engine.run(n_steps=30)
state2 = engine.get_full_state()
print(f"    Step:  {state2['step']}")
print(f"    Phase: {state2['phase']['current']}")
print(f"    E:     {state2['energy']['total']:.4f}")

# 6. Perturbation
print("\n[6] Injecting perturbation (PLASMA trigger)...")
engine.inject_perturbation(energy=3.0)
engine.run(n_steps=10)
state3 = engine.get_full_state()
print(f"    Phase after perturbation: {state3['phase']['current']}")
print(f"    Energy: {state3['energy']['total']:.4f}")

# 7. Recovery
print("\n[7] Running 50 steps for recovery...")
engine.run(n_steps=50)
state4 = engine.get_full_state()
print(f"    Phase after recovery: {state4['phase']['current']}")
print(f"    Energy: {state4['energy']['total']:.4f}")
print(f"    Betti:  {state4['topology']['betti']}")

# 8. JSON serialization
print("\n[8] Testing JSON serialization...")
json_str = engine.to_json()
print(f"    JSON size: {len(json_str)} bytes")

# 9. Performance benchmark
print("\n[9] Performance benchmark (100 steps)...")
engine2 = create_demo_engine(n_cores=30, dim=3)
t0 = time.time()
engine2.run(n_steps=100)
elapsed = time.time() - t0
print(f"    30 cores x 100 steps: {elapsed:.2f}s ({100/elapsed:.1f} steps/s)")

print("\n" + "=" * 70)
print("  ALL TESTS PASSED!")
print("=" * 70)
