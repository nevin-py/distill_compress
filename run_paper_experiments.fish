#!/usr/bin/env fish
#
# Comprehensive experiment runner for publication-ready results
# Generates all tables, figures, and analysis for the paper
#

set -x TOKENIZERS_PARALLELISM false

echo "=============================================="
echo "  KAN Distillation: Full Experiment Suite"
echo "=============================================="

# Configuration
set SEEDS 3
set EPOCHS 10
set BATCH_SIZE 8
set OUTPUT_DIR results/paper

mkdir -p $OUTPUT_DIR

# ==============================================================
# PART 1: Main Evaluation (Multi-Dataset, Multi-Model)
# ==============================================================
echo ""
echo "PART 1: Main Evaluation"
echo "----------------------------------------------"

python experiments/run_evaluation.py \
    --models kan simple-mlp \
    --datasets imdb sst2 rotten_tomatoes ag_news cola \
    --seeds $SEEDS \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --output-dir $OUTPUT_DIR/main \
    --experiment-name full_evaluation

# ==============================================================
# PART 2: Ablation Studies
# ==============================================================
echo ""
echo "PART 2: Ablation Studies"
echo "----------------------------------------------"

python experiments/ablation_study.py \
    --dataset sst2 \
    --epochs 5 \
    --seeds $SEEDS \
    --output-dir $OUTPUT_DIR/ablation \
    --train-subset 10000 \
    --test-subset 2000

# ==============================================================
# PART 3: Statistical Significance Tests
# ==============================================================
echo ""
echo "PART 3: Statistical Significance Tests"
echo "----------------------------------------------"

python experiments/significance_tests.py \
    --results-file $OUTPUT_DIR/main/full_evaluation_aggregated.json \
    --output-dir $OUTPUT_DIR/stats \
    --reference-model kan

# ==============================================================
# PART 4: Pareto Plots and Visualizations
# ==============================================================
echo ""
echo "PART 4: Generating Plots"
echo "----------------------------------------------"

python experiments/plot_pareto.py \
    --results-file $OUTPUT_DIR/main/full_evaluation_aggregated.json \
    --output-dir $OUTPUT_DIR/plots \
    --teacher-accuracy 0.92

# ==============================================================
# PART 5: Error Analysis and Interpretability
# ==============================================================
echo ""
echo "PART 5: Error Analysis"
echo "----------------------------------------------"

python experiments/error_analysis.py \
    --dataset sst2 \
    --output-dir $OUTPUT_DIR/error_analysis \
    --test-subset 2000

# ==============================================================
# SUMMARY
# ==============================================================
echo ""
echo "=============================================="
echo "  Experiment Suite Complete!"
echo "=============================================="
echo ""
echo "Results saved to: $OUTPUT_DIR/"
echo ""
echo "Generated artifacts:"
echo "  - LaTeX tables: $OUTPUT_DIR/main/*.tex"
echo "  - Ablation tables: $OUTPUT_DIR/ablation/*.tex"
echo "  - Significance tests: $OUTPUT_DIR/stats/*.tex"
echo "  - Plots: $OUTPUT_DIR/plots/*.pdf"
echo "  - Error analysis: $OUTPUT_DIR/error_analysis/"
echo ""
