"""Test WebSocket connection to the running server."""
import asyncio
import json
import websockets

async def test():
    async with websockets.connect('ws://localhost:8765') as ws:
        msg = await asyncio.wait_for(ws.recv(), timeout=5)
        data = json.loads(msg)
        print('WebSocket connected! State received:')
        print(f'  step:    {data.get("step", "?")}')
        print(f'  cores:   {len(data.get("cores", []))}')
        print(f'  edges:   {len(data.get("edges", []))}')
        phase = data.get("phase", {})
        print(f'  phase:   {phase.get("current", "?")}')
        print(f'  phi:     {phase.get("order_parameter", "?"):.4f}')
        energy = data.get("energy", {})
        print(f'  energy:  {energy.get("total", 0):.2f}')
        topo = data.get("topology", {})
        print(f'  betti:   {topo.get("betti", "?")}')
        # Check a core has correct fields
        if data.get("cores"):
            c = data["cores"][0]
            print(f'  core[0]: type={c.get("core_type","?")} act={c.get("activation",0):.3f} label={c.get("label","?")}')
        print('SUCCESS!')

asyncio.get_event_loop().run_until_complete(test())
