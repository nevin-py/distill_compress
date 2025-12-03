"""
Experiments module for comprehensive evaluation.
"""

from .run_evaluation import (
    ExperimentConfig,
    ExperimentResult,
    DistillationTrainer,
    InferenceBenchmarker,
    run_single_experiment,
    aggregate_results,
    create_student_model,
    set_seed,
    get_teacher_accuracy,
    save_results,
    generate_latex_table
)

from .benchmark_inference import (
    ComprehensiveBenchmark,
    LatencyResult,
    ThroughputResult,
    MemoryResult
)

# Alias for backward compatibility
ComprehensiveEvaluator = None  # Will be added

__all__ = [
    'ExperimentConfig',
    'ExperimentResult', 
    'DistillationTrainer',
    'InferenceBenchmarker',
    'run_single_experiment',
    'aggregate_results',
    'create_student_model',
    'set_seed',
    'get_teacher_accuracy',
    'save_results',
    'generate_latex_table',
    'ComprehensiveBenchmark',
    'LatencyResult',
    'ThroughputResult',
    'MemoryResult'
]
