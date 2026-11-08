#!/usr/bin/env python3
"""
Collision Analysis Script

Analyzes collision physics data to detect bounces and validate physics compliance.
Works with JSONL data from generate_collision.py.

Usage:
    python3 scripts/analyze_collisions.py <jsonl_file>

Output:
    - Bounce detection statistics
    - Energy conservation analysis
    - Ground penetration check
    - Per-simulation summaries

Developer: Kenan AY
Stage: 6.2 - Collision Detection
"""

import json
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Optional
import math


@dataclass
class CollisionEvent:
    """Detected collision event"""
    frame: int
    time_s: float
    position: Tuple[float, float, float]
    velocity_before: Tuple[float, float, float]
    velocity_after: Tuple[float, float, float]
    velocity_change: float  # Magnitude
    restitution_effective: float  # vz_after / vz_before


@dataclass
class SimulationAnalysis:
    """Analysis results for one simulation"""
    sim_id: str
    num_frames: int
    collisions: List[CollisionEvent]
    min_height: float
    max_height: float
    ground_penetrations: int
    final_velocity_magnitude: float
    is_resting: bool
    energy_initial: float
    energy_final: float
    energy_ratio: float


def magnitude(vec: Tuple[float, float, float]) -> float:
    """Vector magnitude"""
    return math.sqrt(sum(x**2 for x in vec))


def detect_collisions(
    frames: List[dict],
    velocity_threshold: float = 5.0,
    ground_level: float = 0.2
) -> List[CollisionEvent]:
    """
    Detect collision events from velocity discontinuities
    
    Args:
        frames: List of frame records for one simulation
        velocity_threshold: Minimum |Δvz| to count as collision (m/s)
        ground_level: Maximum z position to consider for ground collision (m)
    
    Returns:
        List of detected collision events
    """
    collisions = []
    
    for i in range(1, len(frames) - 1):
        prev = frames[i - 1]
        curr = frames[i]
        next_frame = frames[i + 1]
        
        z_pos = curr['position_m'][2]
        vz_before = prev['velocity_m_s'][2]
        vz_after = next_frame['velocity_m_s'][2]
        
        # Detect bounce: velocity reversal near ground
        if z_pos < ground_level and vz_before < -1.0 and vz_after > 1.0:
            delta_vz = abs(vz_after - vz_before)
            
            if delta_vz >= velocity_threshold:
                # Calculate effective restitution
                restitution = abs(vz_after / vz_before) if vz_before != 0 else 0.0
                
                event = CollisionEvent(
                    frame=curr['frame'],
                    time_s=curr['time_s'],
                    position=tuple(curr['position_m']),
                    velocity_before=tuple(prev['velocity_m_s']),
                    velocity_after=tuple(next_frame['velocity_m_s']),
                    velocity_change=delta_vz,
                    restitution_effective=restitution
                )
                collisions.append(event)
    
    return collisions


def calculate_energy(mass: float, velocity: Tuple[float, float, float], height: float) -> float:
    """
    Calculate total mechanical energy (kinetic + potential)
    
    Args:
        mass: Mass in kg
        velocity: Velocity vector (m/s)
        height: Height above ground (m)
    
    Returns:
        Total energy in Joules
    """
    g = 9.81
    v_mag = magnitude(velocity)
    kinetic = 0.5 * mass * v_mag ** 2
    potential = mass * g * height
    return kinetic + potential


def analyze_simulation(sim_id: str, frames: List[dict]) -> SimulationAnalysis:
    """
    Analyze one simulation for collision events and physics compliance
    
    Args:
        sim_id: Simulation identifier
        frames: List of frame records
    
    Returns:
        SimulationAnalysis with detected events and metrics
    """
    # Detect collisions
    collisions = detect_collisions(frames)
    
    # Track heights
    heights = [f['position_m'][2] for f in frames]
    min_height = min(heights)
    max_height = max(heights)
    
    # Count ground penetrations (z < 0)
    penetrations = sum(1 for h in heights if h < 0.0)
    
    # Final state
    final_frame = frames[-1]
    final_vel = magnitude(final_frame['velocity_m_s'])
    is_resting = final_vel < 0.5 and final_frame['position_m'][2] < 1.0
    
    # Energy analysis
    mass = frames[0]['mass_kg']
    energy_initial = calculate_energy(
        mass,
        tuple(frames[0]['velocity_m_s']),
        frames[0]['position_m'][2]
    )
    energy_final = calculate_energy(
        mass,
        tuple(final_frame['velocity_m_s']),
        final_frame['position_m'][2]
    )
    energy_ratio = energy_final / energy_initial if energy_initial > 0 else 0.0
    
    return SimulationAnalysis(
        sim_id=sim_id,
        num_frames=len(frames),
        collisions=collisions,
        min_height=min_height,
        max_height=max_height,
        ground_penetrations=penetrations,
        final_velocity_magnitude=final_vel,
        is_resting=is_resting,
        energy_initial=energy_initial,
        energy_final=energy_final,
        energy_ratio=energy_ratio
    )


def print_summary(analyses: List[SimulationAnalysis]):
    """Print aggregate statistics"""
    print("\n" + "="*60)
    print("COLLISION ANALYSIS SUMMARY")
    print("="*60)
    
    total_sims = len(analyses)
    total_collisions = sum(len(a.collisions) for a in analyses)
    total_penetrations = sum(a.ground_penetrations for a in analyses)
    resting_count = sum(1 for a in analyses if a.is_resting)
    
    print(f"\nSimulations analyzed: {total_sims}")
    print(f"Total collisions detected: {total_collisions}")
    print(f"Average collisions per sim: {total_collisions / total_sims:.2f}")
    print(f"Simulations ending at rest: {resting_count} ({resting_count/total_sims*100:.1f}%)")
    print(f"Ground penetrations: {total_penetrations} frames")
    
    # Restitution statistics
    all_restitutions = [
        c.restitution_effective
        for a in analyses
        for c in a.collisions
    ]
    
    if all_restitutions:
        avg_restitution = sum(all_restitutions) / len(all_restitutions)
        min_restitution = min(all_restitutions)
        max_restitution = max(all_restitutions)
        
        print(f"\nRestitution coefficient:")
        print(f"  Configured: 0.70")
        print(f"  Effective mean: {avg_restitution:.3f}")
        print(f"  Effective range: [{min_restitution:.3f}, {max_restitution:.3f}]")
    
    # Energy conservation
    energy_ratios = [a.energy_ratio for a in analyses]
    avg_energy_ratio = sum(energy_ratios) / len(energy_ratios)
    
    print(f"\nEnergy conservation:")
    print(f"  Average final/initial: {avg_energy_ratio:.3f}")
    print(f"  Expected: < 1.0 (energy loss from friction/bounce)")
    
    # Height statistics
    all_min_heights = [a.min_height for a in analyses]
    all_max_heights = [a.max_height for a in analyses]
    
    print(f"\nHeight range:")
    print(f"  Max drop height: {max(all_max_heights):.2f}m")
    print(f"  Min approach: {min(all_min_heights):.3f}m")
    
    # Physics compliance
    print(f"\n{'='*60}")
    print("PHYSICS COMPLIANCE")
    print("="*60)
    
    if total_penetrations == 0:
        print("✅ No ground penetrations - perfect!")
    else:
        print(f"⚠️  {total_penetrations} ground penetrations detected")
        print(f"   ({total_penetrations / (total_sims * analyses[0].num_frames) * 100:.2f}% of frames)")
    
    if avg_energy_ratio < 1.0:
        print(f"✅ Energy decreases as expected ({avg_energy_ratio:.3f})")
    else:
        print(f"⚠️  Energy increases ({avg_energy_ratio:.3f}) - physics violation!")
    
    if 0.2 <= avg_restitution <= 0.8:
        print(f"✅ Restitution realistic ({avg_restitution:.3f})")
    else:
        print(f"⚠️  Restitution unusual ({avg_restitution:.3f})")


def print_detailed_examples(analyses: List[SimulationAnalysis], num_examples: int = 3):
    """Print detailed analysis for a few example simulations"""
    print(f"\n{'='*60}")
    print(f"DETAILED EXAMPLES (first {num_examples} simulations)")
    print("="*60)
    
    for analysis in analyses[:num_examples]:
        print(f"\n--- {analysis.sim_id} ---")
        print(f"Frames: {analysis.num_frames}")
        print(f"Height range: {analysis.min_height:.3f}m to {analysis.max_height:.2f}m")
        print(f"Collisions detected: {len(analysis.collisions)}")
        print(f"Ground penetrations: {analysis.ground_penetrations}")
        print(f"Final state: {'RESTING' if analysis.is_resting else 'MOVING'} "
              f"(v={analysis.final_velocity_magnitude:.2f} m/s)")
        print(f"Energy ratio: {analysis.energy_ratio:.3f} "
              f"({analysis.energy_initial:.2f}J → {analysis.energy_final:.2f}J)")
        
        if analysis.collisions:
            print(f"\nCollision events:")
            for i, c in enumerate(analysis.collisions, 1):
                print(f"  {i}. Frame {c.frame} (t={c.time_s:.2f}s):")
                print(f"     Position: z={c.position[2]:.3f}m")
                print(f"     Velocity: {c.velocity_before[2]:.2f} → {c.velocity_after[2]:.2f} m/s")
                print(f"     |Δv|: {c.velocity_change:.2f} m/s")
                print(f"     Restitution: {c.restitution_effective:.3f}")


def main():
    """Main function"""
    if len(sys.argv) < 2:
        print("Usage: python3 analyze_collisions.py <jsonl_file>")
        sys.exit(1)
    
    jsonl_file = Path(sys.argv[1])
    
    if not jsonl_file.exists():
        print(f"Error: File not found: {jsonl_file}")
        sys.exit(1)
    
    print(f"Analyzing collision data: {jsonl_file.name}")
    
    # Load data grouped by simulation
    simulations = {}
    
    with jsonl_file.open('r') as f:
        for line in f:
            record = json.loads(line)
            sim_id = record['simulation_id']
            
            if sim_id not in simulations:
                simulations[sim_id] = []
            
            simulations[sim_id].append(record)
    
    print(f"Loaded {len(simulations)} simulations")
    
    # Analyze each simulation
    analyses = []
    
    for sim_id, frames in sorted(simulations.items()):
        # Sort frames by frame number
        frames.sort(key=lambda f: f['frame'])
        analysis = analyze_simulation(sim_id, frames)
        analyses.append(analysis)
    
    # Print results
    print_summary(analyses)
    print_detailed_examples(analyses)
    
    print(f"\n{'='*60}")
    print("Analysis complete!")
    print("="*60)


if __name__ == "__main__":
    main()
