"""Task 3 LCEL Chain: Quantum Computing vs AI Across Criticality Levels."""

from __future__ import annotations

from typing import Any, Optional

from langchain_core.runnables import Runnable

from src.chains.base import ChainExecutionResult, execute_structured_task
from src.config import Settings
from src.prompts.task3_prompt import DEFAULT_TASK3_QUESTION, build_task3_prompt
from src.schemas import (
    ComparisonDimension,
    CriticalityApplication,
    HighCriticalityResearchApplication,
    HybridQuantumClassicalAnalysis,
    QuantumAlgorithmSummary,
    QuantumFundamentals,
    QuantumVsAIAnalysis,
)


def build_mock_quantum_analysis(task_question: str) -> QuantumVsAIAnalysis:
    """Return a deterministic, schema-validated mock response for offline testing."""
    return QuantumVsAIAnalysis(
        task_question=task_question,
        executive_summary=(
            "Quantum computers do not universally outperform classical computers or classical AI. "
            "They offer theoretical speedups only on narrow mathematical problems like factoring, "
            "quantum simulation, and structured search. Ordinary work such as text processing, "
            "sorting, and everyday ML inference remains much faster and cheaper on CPUs and GPUs, "
            "and high-criticality quantum efforts stay strictly in research and decision support."
        ),
        universally_outperforms_classical=False,
        quantum_fundamentals=QuantumFundamentals(
            classical_bits_vs_qubits=(
                "A classical bit is always 0 or 1, manipulated by deterministic logic gates. A "
                "qubit holds a complex linear combination alpha|0> + beta|1> until measured, at "
                "which point it collapses to a single 0 or 1 outcome."
            ),
            superposition=(
                "An n-qubit register can hold amplitudes across 2^n basis states at once before "
                "measurement. Because reading the register returns only one sample, algorithms must "
                "steer probability amplitudes rather than simply testing all answers in parallel."
            ),
            entanglement=(
                "Entanglement links qubits so the full system state cannot be described as separate "
                "single qubits. Gates acting on one qubit affect correlations across the whole "
                "register, enabling transformations classical probabilities cannot mimic efficiently."
            ),
            quantum_interference=(
                "Quantum circuits apply phase rotations so wrong-answer amplitudes cancel each other "
                "out while right-answer amplitudes add up constructively before measurement."
            ),
            quantum_algorithms=[
                QuantumAlgorithmSummary(
                    algorithm_name="Shor's Algorithm",
                    problem_domain="Integer factoring and discrete logarithms",
                    theoretical_speedup="Exponential speedup over the best known classical factoring methods",
                    practical_caveat=(
                        "Breaking real RSA encryption requires millions of physical qubits with full "
                        "fault-tolerant error correction, which does not exist yet."
                    ),
                ),
                QuantumAlgorithmSummary(
                    algorithm_name="Grover's Algorithm",
                    problem_domain="Unstructured search",
                    theoretical_speedup="Quadratic speedup O(sqrt(N)) compared to classical O(N)",
                    practical_caveat=(
                        "Building the quantum oracle and paying error-correction clock overheads "
                        "usually wipes out practical gains on realistic problem sizes."
                    ),
                ),
                QuantumAlgorithmSummary(
                    algorithm_name="QAOA and VQE (Variational Hybrids)",
                    problem_domain="Combinatorial optimization and small-molecule chemistry",
                    theoretical_speedup="Heuristic; no proof of general exponential speedup",
                    practical_caveat=(
                        "Current NISQ hardware noise, shot counts, and flat optimization landscapes "
                        "(barren plateaus) limit scaling."
                    ),
                ),
            ],
            hardware_limitations=[
                "Qubits lose coherence quickly (short T1/T2 times), capping circuit depth.",
                "Two-qubit gates and state measurements still have significant error rates on NISQ chips.",
                "Fault-tolerant error correction needs hundreds or thousands of physical qubits per logical qubit.",
                "Cryogenic cooling, control wiring, and loading classical data into quantum states create heavy bottlenecks.",
            ],
        ),
        low_criticality_applications=[
            CriticalityApplication(
                application_name="Quantum Random Number Generation and Teaching Demos",
                suitability=(
                    "Useful for generating physical entropy and running small classroom or research "
                    "circuits where queue wait times do not matter."
                ),
                key_constraint=(
                    "Cloud QPU queues and cost make classical random generators much simpler for "
                    "normal software."
                ),
            ),
            CriticalityApplication(
                application_name="Small Graph and Scheduling Prototypes",
                suitability=(
                    "Good for testing QAOA formulations on toy routing or scheduling problems."
                ),
                key_constraint=(
                    "Classical solvers like MILP and simulated annealing are still faster, cheaper, "
                    "and deterministic."
                ),
            ),
        ],
        medium_criticality_applications=[
            CriticalityApplication(
                application_name="Offline Supply-Chain Optimization Pilots",
                suitability=(
                    "Hybrid solvers can propose candidate delivery or warehouse schedules offline "
                    "while classical software checks every constraint."
                ),
                key_constraint=(
                    "Noisy probabilistic results must pass deterministic business-rule checks before "
                    "any dispatch happens."
                ),
            ),
            CriticalityApplication(
                application_name="Financial Risk-Sampling Prototypes",
                suitability=(
                    "Studied as a future way to speed up Monte Carlo pricing alongside established "
                    "classical risk systems."
                ),
                key_constraint=(
                    "Data-loading overhead and hardware noise keep it out of live production risk "
                    "pipelines for now."
                ),
            ),
        ],
        high_criticality_research_applications=[
            HighCriticalityResearchApplication(
                application_name="Molecular Simulation for Drug Discovery",
                research_or_decision_support_only=True,
                scientific_value=(
                    "Promising long-term research tool for estimating reaction energies in complex "
                    "molecules that are hard for classical approximations."
                ),
                why_not_autonomous=(
                    "Results are noisy and probabilistic; every candidate molecule still requires "
                    "classical modeling, lab synthesis, and clinical trials."
                ),
            ),
            HighCriticalityResearchApplication(
                application_name="Post-Quantum Cryptography and Grid Resilience Studies",
                research_or_decision_support_only=True,
                scientific_value=(
                    "Helps security engineers plan post-quantum encryption upgrades and test "
                    "offline power-grid models."
                ),
                why_not_autonomous=(
                    "NISQ chips lack determinism and safety certification, so live grid switches and "
                    "critical interlocks must remain classical."
                ),
            ),
        ],
        comparison_dimensions=[
            ComparisonDimension(
                dimension="Execution Model & Repeatability",
                classical_computing="Deterministic bit logic with exact, repeatable outputs.",
                classical_ai_ml="Statistical matrix math on CPUs/GPUs; reproducible with fixed seeds.",
                quantum_computing="Probabilistic sampling from superposed and entangled quantum states.",
                verdict="Classical systems win whenever exact repeatability is required.",
            ),
            ComparisonDimension(
                dimension="Best-Fit Workloads",
                classical_computing="Sorting, text processing, databases, web backends, and OS control.",
                classical_ai_ml="Language, vision, recommendations, and pattern learning on big data.",
                quantum_computing="Integer factoring, Hamiltonian chemistry simulation, structured search.",
                verdict="Quantum advantage is narrow and problem-specific, not universal.",
            ),
            ComparisonDimension(
                dimension="Hardware Reliability",
                classical_computing="Mature silicon with ECC memory and extremely low error rates.",
                classical_ai_ml="Mature GPU/TPU clusters with standardized floating-point math.",
                quantum_computing="Early noisy NISQ hardware needing heavy error correction overhead.",
                verdict="Classical hardware is far more reliable today.",
            ),
            ComparisonDimension(
                dimension="Data Input & Bandwidth",
                classical_computing="Fast RAM and NVMe streaming gigabytes per second.",
                classical_ai_ml="High-bandwidth HBM memory built for large training batches.",
                quantum_computing="Slow state preparation and repeated measurement shot bottlenecks.",
                verdict="Data-heavy ETL, text, and ML workloads belong on classical machines.",
            ),
            ComparisonDimension(
                dimension="Safety & Criticality Readiness",
                classical_computing="Proven and certifiable for medical, avionics, and financial systems.",
                classical_ai_ml="Suitable for assistive and medium-risk tasks with human guardrails.",
                quantum_computing="Research and offline decision-support only; not autonomous-safe.",
                verdict="Never rely on quantum hardware for autonomous safety-critical control.",
            ),
        ],
        why_classical_remains_optimal_for_ordinary_tasks=(
            "Ordinary tasks like text processing, string parsing, JSON handling, database queries, "
            "and sorting belong on classical computers. Classical sorting already runs in O(n log n) "
            "time without expensive quantum state setup. Simply loading n text items or numbers into "
            "a quantum register takes at least O(n) classical steps, which wipes out any theoretical "
            "speedup while adding noise, cryogenic cost, and probabilistic readout errors."
        ),
        hybrid_quantum_classical_approaches=HybridQuantumClassicalAnalysis(
            architecture_pattern=(
                "A classical CPU/GPU handles data preparation, error mitigation, and optimizer updates, "
                "while sending small parameterized circuits (such as VQE or QAOA) to a quantum chip "
                "and reading back bitstring samples."
            ),
            candidate_workloads=[
                "Small molecular energy estimation (VQE) in computational chemistry.",
                "Benchmarking QAOA on constrained optimization subproblems.",
                "Training classical AI surrogate models on quantum simulation outputs.",
            ],
            limitations=[
                "Repeated network round-trips and shot sampling add high latency per step.",
                "Barren plateaus flatten gradients as circuits grow, stalling classical optimizers.",
                "Hardware noise distorts expectation values before useful scale is reached.",
            ],
        ),
        final_conclusion=(
            "Quantum computing does not replace classical computing or classical AI. Ordinary text "
            "processing, sorting, and production ML stay firmly classical, while quantum hardware "
            "targets narrow scientific and algebraic problems in hybrid research—never autonomous "
            "high-criticality systems."
        ),
    )


def run_quantum_chain(
    settings: Settings,
    *,
    user_context: Optional[str] = None,
    task_question: str = DEFAULT_TASK3_QUESTION,
    mock: bool = False,
    llm_override: Optional[Any] = None,
    chain_override: Optional[Runnable[dict[str, Any], Any]] = None,
) -> ChainExecutionResult[QuantumVsAIAnalysis]:
    """Execute Task 3 (Quantum Computing vs AI) via LCEL or explicit mock mode."""
    return execute_structured_task(
        task_id=3,
        task_name="quantum_vs_ai",
        task_question=task_question,
        prompt=build_task3_prompt(),
        schema_cls=QuantumVsAIAnalysis,
        mock_factory=build_mock_quantum_analysis,
        settings=settings,
        user_context=user_context,
        mock=mock,
        llm_override=llm_override,
        chain_override=chain_override,
    )
