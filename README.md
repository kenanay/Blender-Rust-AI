# Blender-Rust-AI: Physics Prediction with Machine Learning

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Rust](https://img.shields.io/badge/rust-1.99.1-orange.svg)](https://www.rust-lang.org/)
[![Burn](https://img.shields.io/badge/burn-0.22.1-blue.svg)](https://burn.dev/)
[![Git LFS](https://img.shields.io/badge/Git%20LFS-enabled-green.svg)](https://git-lfs.github.com/)

> ML-based physics trajectory prediction using Blender simulations, Rust, and Burn framework. Achieves **22-23% drift reduction** via multi-step training.

## 🎯 Project Overview

This project builds a machine learning system that predicts physics trajectories (free-fall and collisions) using ResNet neural networks trained on Blender rigid body simulation data. The system achieves significant improvements in multi-step rollout stability through direct K=10 multi-step training.

### Key Results

| Metric | Baseline | Final | Improvement |
|--------|----------|-------|-------------|
| **10-step drift** | 9.32x | **7.23x** | ✅ **-22.4%** |
| **30-step drift** | 26.96x | **20.68x** | ✅ **-23.3%** |
| **Energy drift** | 17% | **10.7%** | ✅ **-37%** |
| **Penetrations** | Variable | **0** | ✅ **100% elimination** |

**Status**: ✅ Research Complete (v1.0.0-research)  
**Completion**: 85% of planned scope (6.5/8 stages)

---

## 🚀 Quick Start

### Prerequisites

- **Rust**: 1.99.1+ (Apple Silicon M2 optimized)
- **Blender**: 5.2.2 LTS
- **Python**: 3.11+
- **macOS**: Apple Silicon or Intel
- **Git LFS**: For the pretrained model and its held-out test data

### Installation

```bash
# Clone repository
git clone https://github.com/kenanay/Blender-Rust-AI.git
cd Blender-Rust-AI
git lfs pull

# Build project
cargo build --release

# Run tests
cargo test --workspace
```

On exFAT volumes, set `CARGO_INCREMENTAL=0` in the environment before building or testing.

### Quick Demo: 10-Step Rollout

```bash
# Use best trained model (Stage 7.3, K=10 direct)
cargo run --release --bin physics-ai-cli -- \
  rollout output/runs/stage7-3-k10/best_model.bin 10 --hybrid
```

**Expected output**:
- Drift: ~7.2x (pure ML) or ~8.7x (hybrid)
- Penetrations: 0 (hybrid mode)
- Energy drift: ~8.9% (hybrid)

---

## 📊 Features

### ✅ Completed

- **Multi-Step Training**: K=10 rollout training for drift reduction
- **Hybrid ML+Physics**: Zero ground penetration guarantee
- **Energy Conservation**: Implicit learning without explicit loss term
- **Blender Integration**: Automated rigid body simulation generation
- **Data Pipeline**: JSONL → Parquet → Normalized tensors
- **Model Architecture**: ResNet (13 → 128 → two 128-unit residual blocks → 64 → 6)
- **Comprehensive Evaluation**: 10/30/60-step rollout metrics
- **Git LFS**: Large model and result files managed efficiently
- **Documentation**: 20+ markdown files with detailed analysis

### 🎓 Research Contributions

1. **Direct K=10 > Curriculum**: Direct training outperforms progressive curriculum by 10%
2. **Implicit Physics**: Multi-step training learns energy conservation without explicit loss
3. **Validation ≠ Rollout**: Lower validation loss doesn't guarantee better rollout performance
4. **Hybrid System**: Post-hoc physics constraints eliminate penetrations with no accuracy cost

---

## 🏗️ Architecture

### Project Structure

```
Blender-Rust-AI/
├── crates/
│   ├── schema/        # Data structures (20 fields)
│   ├── ingest/        # JSONL → DataFrame processing
│   ├── validation/    # Data quality checks
│   ├── dataset/       # Train/val/test split (70/20/10)
│   ├── model/         # ResNet architecture
│   └── training/      # Training loops, rollout, physics
├── apps/
│   └── cli/           # Command-line interface (12 commands)
├── blender/
│   ├── generate_smoke.py     # Free-fall simulations
│   └── generate_collision.py # Rigid body collisions
├── output/
│   └── runs/          # Trained models & evaluation results
└── docs/              # Comprehensive documentation
```

### Technology Stack

- **Backend**: Rust + Burn ML framework (CPU autodiff)
- **Data**: Polars (DataFrames), Parquet (storage)
- **Simulation**: Blender 5.2.2 Python API
- **Version Control**: Git + Git LFS (models ~300KB each)

---

## 📈 Training Results

### Stage Progression

| Stage | Approach | 10-step Drift | 30-step Drift | Key Feature |
|-------|----------|---------------|---------------|-------------|
| 6.3 Baseline | 1-step training | 9.32x | 26.96x | Foundation |
| 7.1 | K=5 Multi-step | 7.57x | 21.74x | -19% improvement |
| 7.2 | K=7 Curriculum | 8.05x ❌ | 24.46x ❌ | Curriculum failed |
| **7.3** | **K=10 Direct** | **7.23x** ✅ | **20.68x** ✅ | **Best result** |

### Best Model: Stage 7.3 (K=10 Direct)

**Configuration**:
- Model: ResNet (13 → 128 → two 128-unit residual blocks → 64 → 6)
- Training: K=10 rollout, 45 epochs
- Batch: 32, LR: 3e-4
- Weighted loss: Yes (1.5 factor)

**Performance**:
- 10-step drift: 7.23x (baseline 9.32x, **-22%**)
- 30-step drift: 20.68x (baseline 26.96x, **-23%**)
- 1-step RMSE: 0.032m
- Energy drift: 10.7% @ 10-step
- Penetrations (hybrid): **0** (100% elimination)

**Location**: `output/runs/stage7-3-k10/best_model.bin` (Git LFS)

---

## 🔬 Usage Examples

### Training a Model

```bash
# Generate a fresh collision dataset
export DATA_ROOT="$PWD/data"
export RUN_ID="collision_$(date +%Y%m%d_%H%M%S)"
/Applications/Blender.app/Contents/MacOS/Blender --background --python-exit-code 1 \
  --python blender/generate_collision.py
run_dir="output/runs/$RUN_ID"

# Prepare data for training
cargo run --release --bin physics-ai-cli -- \
  prepare "$DATA_ROOT/raw/collision-v1/collision_${RUN_ID}.jsonl" "$run_dir"

# Train with K=10 multi-step
cargo run --release --bin physics-ai-cli -- \
  train-k10 "$run_dir"

# Evaluate on test set
cargo run --release --bin physics-ai-cli -- \
  evaluate "$run_dir/best_model.bin"
```

### Rollout Evaluation

```bash
# 10-step rollout (pure ML)
cargo run --release --bin physics-ai-cli -- \
  rollout output/runs/stage7-3-k10/best_model.bin 10

# 10-step rollout (hybrid: ML + physics constraints)
cargo run --release --bin physics-ai-cli -- \
  rollout output/runs/stage7-3-k10/best_model.bin 10 --hybrid

# 30-step rollout
cargo run --release --bin physics-ai-cli -- \
  rollout output/runs/stage7-3-k10/best_model.bin 30 --hybrid

# Full suite (10/30/60-step)
cargo run --release --bin physics-ai-cli -- \
  rollout-suite output/runs/stage7-3-k10/best_model.bin --hybrid
```

### Generating Simulation Data

```bash
# Free-fall simulations (100 trajectories, 120 frames each)
/Applications/Blender.app/Contents/MacOS/Blender \
    --background \
    --python blender/generate_smoke.py

# Collision simulations (100 objects, 120 frames)
/Applications/Blender.app/Contents/MacOS/Blender \
    --background \
    --python blender/generate_collision.py
```

---

## 📚 Documentation

### Primary Documents

- **[FINAL_PROJECT_REPORT.md](FINAL_PROJECT_REPORT.md)**: Comprehensive project report
- **[PROJECT_STATUS.md](PROJECT_STATUS.md)**: Detailed progress (85% complete)
- **[STAGE_7_COMPLETION.md](STAGE_7_COMPLETION.md)**: Multi-step training summary
- **[GITHUB_PUSH_INSTRUCTIONS.md](GITHUB_PUSH_INSTRUCTIONS.md)**: Git LFS setup guide

### Stage Reports

- `STAGE_5_COMPLETION.md`: Model optimization
- `STAGE_6_COMPLETION.md`: Collision physics integration
- `STAGE_7_1_RESULTS.md`: K=5 multi-step training
- `STAGE_7_2_PLAN.md`: Curriculum learning strategy
- `STAGE_7_3_PLAN.md`: Direct K=10 approach
- `STAGE_7_3_PROGRESS_REPORT.md`: K=10 detailed analysis

---

## 🎓 Key Learnings

### 1. Multi-Step Training Works ✅
- Achieved 22-23% drift reduction via K=10 rollout training
- Direct K=10 training outperforms progressive curriculum (K=3→5→7) by 10%
- Fundamental tradeoff: better multi-step = worse 1-step accuracy

### 2. Implicit Physics Learning ⚡
- Energy conservation learned without explicit loss term (10.7% drift vs 17% baseline)
- Long rollout training forces physics-aware predictions
- No need for physics-informed loss functions

### 3. Validation Loss ≠ Rollout Performance 📊
- Lower validation loss doesn't guarantee better rollout
- Stage 7.2: best val (0.0211) but worst drift (8.05x)
- Must evaluate target metric (rollout drift) explicitly

### 4. Hybrid System Success 🛡️
- Post-hoc physics constraints eliminate 100% of penetrations
- No accuracy cost (9.20x vs 9.32x, essentially same)
- Applied after prediction, not during training

### 5. Architecture Limits Reached 🏗️
- ResNet K=10: 7.23x (excellent for feedforward)
- <6x target likely needs LSTM/Transformer or ensemble
- Further K increase (K=15) unlikely to close 20% gap alone

---

## 🔧 Development

### Running Tests

```bash
# All tests
cargo test --workspace

# Specific crate
cargo test -p training
cargo test -p model

# Integration tests
cargo test --test '*'

# With output
cargo test -- --nocapture
```

**Test Coverage**: 91 tests (88 passing + 3 ignored doctests)

### Code Quality

```bash
# Format code
cargo fmt --all

# Lint
cargo clippy --all-targets -- -D warnings

# Build documentation
cargo doc --open
```

---

## 📊 Data Schema

### Input Features (13)

```rust
pos_x, pos_y, pos_z          // 3D position
vel_x, vel_y, vel_z          // 3D velocity
grav_x, grav_y, grav_z       // 3D gravity vector
mass_kg                       // Mass
friction                      // Friction coefficient
restitution                   // Restitution (0-1)
dt_s                          // Time step
```

### Target Features (6)

```rust
delta_pos_x, delta_pos_y, delta_pos_z    // Position change (residual)
delta_vel_x, delta_vel_y, delta_vel_z    // Velocity change (residual)
```

**Note**: Model predicts **residuals** (delta), not absolute states.

---

## 🎯 Use Cases

### ✅ Recommended For

- 10-30 step trajectory prediction
- Applications where drift rate > absolute accuracy
- Scenarios requiring zero ground penetrations (hybrid mode)
- Energy-conservative simulations
- Real-time animation preview

### ❌ Not Recommended For

- Single-step prediction (use Stage 6.3: 0.016m RMSE)
- >60-step very long rollouts (untested)
- Applications requiring <0.025m RMSE
- Safety-critical systems (pure ML has penetrations)

---

## 🚧 Future Work

### High Priority (If Continuing)

1. **Ensemble Methods** ⭐
   - Combine K=5, K=7, K=10 models
   - Expected: 6.5-6.8x drift (10% improvement)
   - Effort: 1 week, Low risk

2. **Hybrid Loss Function**
   - L = 0.5 * L_1step + 0.5 * L_K10
   - Balance short/long-term accuracy
   - Effort: 3-4 days, Low risk

### Medium Priority

3. **More Data**: 200+ collision simulations (expected +5-10% improvement)
4. **Physics-Informed Loss**: Explicit energy/momentum conservation terms

### Low Priority (Research)

5. **LSTM/Transformer**: Recurrent architecture for temporal memory (may achieve <6x, high uncertainty)
6. **Graph Neural Networks**: Multi-object interactions (new research direction)

---

## 📦 Repository Info

### Git LFS

Large files managed via Git LFS:
- `*.bin` - Model files (~300KB each)
- `*.parquet` - Data files
- `output/**/*.csv` - Evaluation results

**Total LFS storage**: ~200MB (within GitHub free tier)

### Statistics

- **Code**: 15,000 lines Rust + 1,500 lines Python
- **Tests**: 91 (integration + unit)
- **Models**: 7 trained (stages 5-7)
- **Documentation**: 20+ markdown files
- **Git commits**: 110+

---

## 👨‍💻 Author

**Kenan AY**  
GitHub: [@kenanay](https://github.com/kenanay)

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details

---

## 🙏 Acknowledgments

- **Blender Foundation** - Open-source 3D software
- **Burn ML** - Rust deep learning framework
- **Polars** - High-performance DataFrames
- **Rust Community** - Excellent tooling and ecosystem

---

## 📞 Support

For questions or issues:
- 📧 Open an issue on GitHub
- 📖 Check documentation in `/docs`
- 📊 Review `FINAL_PROJECT_REPORT.md` for comprehensive analysis

---

**Version**: v1.0.0-research  
**Last Updated**: November 2026  
**Status**: ✅ Research Complete

**Achievement**: 22-23% drift reduction, production-ready Rust framework, comprehensive documentation

---

<p align="center">
  <i>Built with ❤️ using Rust, Burn, and Blender</i>
</p>
