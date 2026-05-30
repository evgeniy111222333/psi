"""
Демонстрація: Кристалізація Концепцій
======================================

Показує як хаотична система ядер самоорганізується через
мінімізацію когнітивної енергії та проходить через фазові переходи:

  FLUID (хаос) → MAGNETIC (домени) → CRYSTAL (знання)

Потім ін'єктуємо протиріччя і спостерігаємо:

  CRYSTAL → PLASMA (руйнування) → MAGNETIC → CRYSTAL (нова структура)
"""

import sys
import os
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from psi.engine import PsiEngine, create_demo_engine
from psi.core import CoreType
from psi.phases import CognitivePhase


def print_state(engine, step):
    """Друкує компактний стан системи."""
    state = engine.get_full_state()
    energy = state['energy']
    phase = state['phase']
    topo = state['topology']
    
    # Фазові емодзі
    phase_emoji = {
        'FLUID': '🌊',
        'MAGNETIC': '🧲',
        'CRYSTAL': '💎',
        'PLASMA': '⚡'
    }
    
    p = phase.get('current', 'FLUID')
    emoji = phase_emoji.get(p, '❓')
    
    print(f"  Крок {step:4d} │ {emoji} {p:9s} │ "
          f"E={energy['total']:8.2f} │ "
          f"T={energy.get('tension', 0):6.2f} U={energy.get('uncertainty', 0):6.2f} "
          f"C={energy.get('contradiction', 0):6.2f} K={energy.get('kinetic', 0):6.2f} │ "
          f"φ={phase.get('order_parameter', 0):.3f} │ "
          f"β₀={topo.get('betti', [0,0,0])[0]} β₁={topo.get('betti', [0,0,0])[1]}")


def run_demo():
    print("=" * 80)
    print("  ПАРАДИГМА Ψ: Демонстрація Кристалізації Концепцій")
    print("=" * 80)
    print()
    
    # === Фаза 1: Створення хаотичної системи ===
    print("▸ Створюємо систему з 40 ядрами у 3D просторі...")
    engine = create_demo_engine(n_cores=40, dim=3)
    print(f"  Ядер: {len(engine.cores)}")
    print(f"  Розмірність: {engine.dim}")
    print()
    
    # === Фаза 2: Спостерігаємо самоорганізацію ===
    print("▸ Фаза 1: FLUID → Початковий хаос")
    print("─" * 80)
    
    for step in range(0, 200, 10):
        engine.run(n_steps=10)
        print_state(engine, step + 10)
    
    print()
    print("▸ Фаза 2: MAGNETIC → Формування доменів")
    print("─" * 80)
    
    for step in range(200, 500, 20):
        engine.run(n_steps=20)
        print_state(engine, step + 20)
    
    print()
    print("▸ Фаза 3: CRYSTAL → Стабільна структура знань")
    print("─" * 80)
    
    for step in range(500, 800, 30):
        engine.run(n_steps=30)
        print_state(engine, step + 30)
    
    # === Фаза 3: Ін'єкція протиріччя ===
    print()
    print("▸ ⚡ ІН'ЄКЦІЯ ПРОТИРІЧЧЯ!")
    print("─" * 80)
    engine.inject_perturbation(energy=3.0)
    
    for step in range(800, 1200, 20):
        engine.run(n_steps=20)
        print_state(engine, step + 20)
    
    # === Підсумок ===
    print()
    print("=" * 80)
    final_state = engine.get_full_state()
    print(f"  Фінальна фаза: {final_state['phase'].get('current', '?')}")
    print(f"  Фінальна енергія: {final_state['energy']['total']:.2f}")
    print(f"  Параметр порядку φ: {final_state['phase'].get('order_parameter', 0):.3f}")
    betti = final_state['topology'].get('betti', [0,0,0])
    print(f"  Топологія: β₀={betti[0]} β₁={betti[1]} β₂={betti[2]}")
    print("=" * 80)


if __name__ == '__main__':
    run_demo()
