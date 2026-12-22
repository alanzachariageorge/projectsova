"""Scripted scenario simulator for M4 verification (Day 12)."""

from sova.sim.scenario_gen import (
    ScenarioSpec,
    SimulatedFrame,
    SimulationResult,
    SimulationSummary,
    generate_scenario_stream,
    load_scenario,
    run_scenario,
    save_timeline_plot,
    sim_run_command,
)

__all__ = [
    "ScenarioSpec",
    "SimulatedFrame",
    "SimulationResult",
    "SimulationSummary",
    "generate_scenario_stream",
    "load_scenario",
    "run_scenario",
    "save_timeline_plot",
    "sim_run_command",
]
