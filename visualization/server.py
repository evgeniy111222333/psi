"""
Paradigm Ψ — Real-Time Visualization Server
=============================================
WebSocket server streaming PsiEngine state to browser clients.

Run:
    python server.py

Then open index.html in a browser.
"""

import asyncio
import json
import sys
import os
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

try:
    import websockets
except ImportError:
    print("[!] websockets not installed. Installing...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "websockets"])
    import websockets

from psi.engine import PsiEngine, create_demo_engine
from psi.core import CoreType

# ---------------------------------------------------------------------------
# Server configuration
# ---------------------------------------------------------------------------
HOST = "localhost"
WS_PORT = 8765
HTTP_PORT = 8080
TICK_RATE = 15          # simulation steps per second (balance speed vs latency)
TICK_INTERVAL = 1.0 / TICK_RATE

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------
engine: PsiEngine = None
clients: set = set()
paused: bool = False


def build_state_payload() -> str:
    """Serialize current engine state to JSON string."""
    return engine.to_json()


async def broadcast(message: str):
    """Send a message to every connected client."""
    if clients:
        await asyncio.gather(
            *(client.send(message) for client in clients),
            return_exceptions=True,
        )


async def handle_command(data: dict):
    """Process an incoming command from a client."""
    global paused, engine

    cmd = data.get("command", "")

    if cmd == "pause":
        paused = True
        engine.pause()
        await broadcast(json.dumps({"type": "info", "message": "Simulation paused"}))

    elif cmd == "resume":
        paused = False
        engine.resume()
        await broadcast(json.dumps({"type": "info", "message": "Simulation resumed"}))

    elif cmd == "reset":
        engine = create_demo_engine(n_cores=30, dim=3)
        paused = False
        await broadcast(json.dumps({"type": "info", "message": "Engine reset"}))

    elif cmd == "set_temperature":
        temp = float(data.get("value", 1.0))
        temp = max(0.01, min(5.0, temp))
        engine.energy_system.temperature = temp
        await broadcast(json.dumps({"type": "info", "message": f"Temperature -> {temp:.2f}"}))

    elif cmd == "inject_concept":
        label = data.get("label", "new_concept")
        pos = data.get("position", None)
        try:
            position = np.array(pos, dtype=np.float64) if pos else None
            engine.inject_concept(
                position=position,
                label=label,
                core_type=CoreType.IDENTITY,
                activation=0.9,
            )
            await broadcast(json.dumps({"type": "info", "message": f"Injected: {label}"}))
        except Exception as exc:
            await broadcast(json.dumps({"type": "error", "message": str(exc)}))

    elif cmd == "inject_perturbation":
        magnitude = float(data.get("magnitude", data.get("energy", 2.0)))
        try:
            engine.inject_perturbation(energy=magnitude)
            await broadcast(json.dumps({"type": "info", "message": f"Perturbation! (E={magnitude:.1f})"}))
        except Exception as exc:
            await broadcast(json.dumps({"type": "error", "message": str(exc)}))


async def client_handler(websocket):
    """Handle a single WebSocket client connection."""
    clients.add(websocket)
    remote = websocket.remote_address
    print(f"[+] Client connected: {remote}  (total: {len(clients)})")

    try:
        # Send initial state
        await websocket.send(build_state_payload())

        async for raw in websocket:
            try:
                data = json.loads(raw)
                await handle_command(data)
            except json.JSONDecodeError:
                await websocket.send(json.dumps({"type": "error", "message": "Invalid JSON"}))
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        clients.discard(websocket)
        print(f"[-] Client disconnected: {remote}  (total: {len(clients)})")


async def simulation_loop():
    """Main simulation tick loop."""
    while True:
        t0 = time.monotonic()

        if not paused:
            try:
                engine.step()
            except Exception:
                traceback.print_exc()

            # Broadcast state
            if clients:
                try:
                    payload = build_state_payload()
                    await broadcast(payload)
                except Exception:
                    traceback.print_exc()

        elapsed = time.monotonic() - t0
        sleep_time = max(0, TICK_INTERVAL - elapsed)
        await asyncio.sleep(sleep_time)


# ---------------------------------------------------------------------------
# Simple HTTP server to serve index.html, style.css, app.js
# ---------------------------------------------------------------------------
async def http_handler(reader, writer):
    """Serve static files for the visualization."""
    request = await reader.read(4096)
    request_line = request.decode('utf-8', errors='ignore').split('\r\n')[0]
    path = request_line.split(' ')[1] if ' ' in request_line else '/'

    viz_dir = os.path.dirname(os.path.abspath(__file__))

    file_map = {
        '/': 'index.html',
        '/index.html': 'index.html',
        '/style.css': 'style.css',
        '/app.js': 'app.js',
    }

    content_types = {
        '.html': 'text/html',
        '.css': 'text/css',
        '.js': 'application/javascript',
    }

    filename = file_map.get(path, None)
    if filename:
        filepath = os.path.join(viz_dir, filename)
        if os.path.exists(filepath):
            ext = os.path.splitext(filename)[1]
            ctype = content_types.get(ext, 'application/octet-stream')
            with open(filepath, 'rb') as f:
                body = f.read()
            header = f"HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
            writer.write(header.encode() + body)
        else:
            writer.write(b"HTTP/1.1 404 Not Found\r\n\r\n404")
    else:
        writer.write(b"HTTP/1.1 404 Not Found\r\n\r\n404")

    await writer.drain()
    writer.close()


async def main():
    global engine

    print("=" * 60)
    print("  Paradigm Psi -- Topological-Energy Intelligence")
    print("  Visualization Server")
    print("=" * 60)

    # Create engine
    print("[*] Creating demo engine with 30 cores in 3D...")
    engine = create_demo_engine(n_cores=30, dim=3)
    print(f"[OK] Engine ready — {len(engine.cores)} cores")

    # Start simulation loop
    sim_task = asyncio.create_task(simulation_loop())

    # Start HTTP server for static files
    http_server = await asyncio.start_server(http_handler, HOST, HTTP_PORT)
    print(f"[OK] HTTP server on http://{HOST}:{HTTP_PORT}")

    # Start WebSocket server
    print(f"[*] WebSocket server starting on ws://{HOST}:{WS_PORT}")
    async with websockets.serve(client_handler, HOST, WS_PORT):
        print(f"[OK] WebSocket on ws://{HOST}:{WS_PORT}")
        print()
        print(f"  >>> Open http://{HOST}:{HTTP_PORT} in your browser <<<")
        print()
        await asyncio.Future()  # run forever


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[x] Server stopped.")
