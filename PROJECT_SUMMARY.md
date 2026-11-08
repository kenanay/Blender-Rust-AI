# Blender-Rust-AI V1.4.0 - Project Summary

**Developer:** Kenan AY  
**Platform:** Mac mini M2 (Apple Silicon)  
**Date:** November 8, 2026  
**Status:** Stage 5 - 75% Complete → Stage 5.4 Multi-step Training Ready 🚀

---

## 📊 Project Statistics

### Codebase
```
Total Code:        ~8,500 lines
├── Rust:          ~6,200 lines (model, training, evaluation)
├── Python:        ~350 lines (Blender simulations)
├── Shell:         ~150 lines
└── Documentation: ~6,800 lines
```

### Test Coverage
```
Total Tests:       80 passing, 2 ignored
├── schema:        8 tests
├── ingest:        4 tests
├── validation:    9 tests
├── dataset:       26 tests
├── model:         7 tests (MLP + ResNet)
├── training:      24 tests (incl. scheduler, multistep)
└── CLI:           2 tests
Success Rate:      100% ✅
```

### Data Generated
```
Simulations:       100 (10x increase from Stage 4)
Total Records:     12,000 (100 sims × 120 frames)
Data Size:         ~4.8 MB JSONL
Training Samples:  8,330 (after 70/20/10 split)
```

### Documentation
```
Main Docs:         6 (README, AUTHORS, STATUS, etc.)
ADRs:              5 (Architecture Decision Records)
Stage Reports:     5 comprehensive reports
Training Logs:     3 experiments documented
```

---

## 🎯 Research Achievements

### Stage 5.1-5.3 Results

**Performance Evolution:**

| Stage | Model | Dataset | Epochs | 1-step RMSE | 10-step RMSE | Drift Factor |
|-------|-------|---------|--------|-------------|--------------|--------------|
| 4 Baseline | MLP 5K | 10 sims | 3 | 0.063m | 0.565m | 8.99x |
| 5.1 Data | MLP 5K | 100 sims | 2 | 0.011m | 0.104m | 10.58x |
| 5.2 ResNet | ResNet 76K | 100 sims | 2 | 0.006m | 0.066m | 10.80x |
| 5.3 Extended | ResNet 76K | 100 sims | 10 | **0.005m** | **0.052m** | **10.03x** |

**Total Improvement (Stage 4 → Stage 5.3):**
- 1-step RMSE: **12.6x better** (0.063m → 0.005m)
- 10-step RMSE: **10.9x better** (0.565m → 0.052m)
- Training stability: Much faster convergence

### Goals Status

**Primary Goals:**
- ✅ 1-step RMSE < 0.02m: **EXCEEDED** (achieved 0.005m - 4x safety margin)
- ❌ 10-step drift < 3x: **IN PROGRESS** (current 10.03x - need 70% reduction)

**Secondary Goals:**
- ✅ Reproducible experiments with SHA-256 validation
- ✅ Generic model system (supports multiple architectures)
- ✅ Comprehensive evaluation pipeline

---

## 🏗️ System Architecture

### Component Hierarchy

```
Blender-Rust-AI/
├── crates/
│   ├── schema/           # Data types (SimulationRecord)
│   ├── ingest/           # JSONL reading and stats
│   ├── validation/       # Physics validation
│   ├── dataset/          # Polars/Parquet pipeline
│   ├── model/            # PhysicsMLP & PhysicsResNet
│   └── training/         # Training loops, evaluation, rollout
│       ├── trainer.rs           # MLP trainer
│       ├── trainer_resnet.rs    # ResNet trainer
│       ├── rollout.rs           # Multi-step evaluation
│       ├── scheduler.rs         # LR schedulers
│       ├── multistep_loss.rs    # Multi-step training loss
│       └── train_multistep.rs   # Multi-step training (TODO)
├── apps/
│   └── cli/              # Command-line interface
│       ├── prepare       # Data preparation
│       ├── train-resnet  # ResNet training
│       ├── train-extended # Extended training (500 epochs)
│       ├── train-long    # Long training (1000 epochs)
│       ├── evaluate      # Model evaluation
│       └── rollout       # Multi-step testing
└── blender/
    └── generate_smoke.py # 100 simulation generator
```

### Data Pipeline

```
Blender Script (Python)
    ↓ 100 diverse simulations
JSONL File (12,000 records)
    ↓ validation
Parquet Files (train/val/test)
    ↓ normalization
Training Tensors (8,330 samples)
    ↓ ResNet training
Best Model (76,486 params)
    ↓ evaluation
Rollout Metrics (1-step, 10-step, 30-step)
```

---

## 🔬 Technical Implementation

### Model Architectures

**PhysicsMLP (Stage 4):**
```
Input (13) → Dense(64) → ReLU → Dense(64) → ReLU → Output (6 deltas)
Parameters: 5,446
```

**PhysicsResNet (Stage 5.2+):**
```
Input (13) 
  → Dense(128) → ReLU
  → ResBlock(128) [skip connection]
  → ResBlock(128) [skip connection]
  → Dense(64) → ReLU
  → Output (6 deltas)
Parameters: 76,486
```

### Training Configurations

**smoke_test** (Stage 4-5.2): 200 epochs, no weight decay  
**extended_training** (Stage 5.3): 500 epochs, weight decay 1e-4  
**long_training**: 1000 epochs, weight decay 1e-4  
**optimized**: 1000 epochs, lr 5e-4, batch 32, weight decay 1e-3

### Evaluation Metrics

**Single-step:**
- Position RMSE/MAE (meters)
- Velocity RMSE/MAE (m/s)

**Multi-step (rollout):**
- Per-step position/velocity RMSE
- Final position RMSE (at step N)
- Drift factor: (N-step RMSE) / (1-step RMSE)
- Window distribution: mean, median, P90, P95, max

---

## 💡 Key Research Insights

### What Works

1. **Larger Dataset** (Stage 5.1)
   - 10x more data → 5.7x better 1-step accuracy
   - Diverse initial conditions critical for generalization

2. **Deeper Architecture** (Stage 5.2)
   - ResNet with skip connections → 1.8x better than MLP
   - 14x more parameters helps but shows diminishing returns

3. **Extended Training** (Stage 5.3)
   - 10 epochs vs 2 epochs → 1.15x better 1-step, 1.27x better 10-step
   - Marginal improvement suggests we're hitting training strategy limits

### What Doesn't Work (for Drift)

1. **More data alone**: 10x dataset → drift unchanged (~10x)
2. **Bigger model alone**: 14x parameters → drift slightly worse
3. **Longer training alone**: 5x epochs → only 7% drift improvement

### Root Cause Analysis

**Why drift persists:**

The fundamental issue is **teacher forcing** in training:
- Models trained on 1-step predictions from ground truth
- Never experience their own prediction errors during training
- Learn single-step accuracy but not multi-step consistency
- Small per-step errors compound over rollouts

**Evidence:**
- Excellent 1-step RMSE (0.005m)
- Poor drift factor (10.03x)
- Gap widens with more steps (linear→quadratic growth)

**Solution:** Multi-step training (Stage 5.4) where model:
- Trains on autoregressive rollouts
- Sees its own prediction errors
- Learns error correction, not just accuracy

---

## 🚀 Stage 5.4: Multi-step Training - Ready to Implement

### Infrastructure Complete ✅

**Components:**
- `multistep_loss.rs`: Loss functions for rollout training
- `train_multistep.rs`: Training loop skeleton
- `MultiStepConfig`: Configuration presets
- Weight generation: linear, exponential
- Rollout data loading for sequences

### Core Implementation TODO ❌

**Critical Requirements:**
1. **Autodiff through rollouts**: Preserve gradients through recursive predictions
2. **Sequence batching**: Handle temporal sequences, not single samples
3. **Modified training loop**: Multi-step forward passes
4. **Curriculum learning**: Gradually increase rollout length (1→3→5→10)

**Estimated Effort**: 6-8 hours focused implementation

**Expected Outcome:**
- Drift reduction from ~10x to <3x ✅
- Slight 1-step accuracy tradeoff (acceptable)
- If successful: Stage 5 complete, advance to Stage 6

### Technical Challenge

```rust
// What we need to implement:
fn train_multistep_batch(
    trainer: &mut PhysicsResNetTrainer,
    initial: Tensor<2>,      // [batch, 13]
    targets: Tensor<3>,      // [batch, num_steps, 13]
    num_steps: usize
) -> Tensor<1> {
    let mut state = initial.require_grad();  // Enable autodiff
    let mut total_loss = Tensor::from_floats([0.0]);
    
    for step in 0..num_steps {
        let delta = trainer.model.forward(state.clone()); // Preserve grads
        state = apply_delta(state, delta);  // Update state
        
        let target = targets.slice([.., step..step+1, ..]);
        let loss = mse(state.clone(), target);
        total_loss = total_loss + loss;  // Accumulate
    }
    
    total_loss  // Gradients flow back through entire rollout
}
```

---

## 📁 Experiment Artifacts

### Directory Structure
```
output/runs/
├── stage5-1-larger-dataset/   # MLP, 100 sims, 2 epochs
│   ├── best_model.bin
│   ├── manifest.json
│   └── rollout_10_steps.csv
├── stage5-2-resnet/           # ResNet, 100 sims, 2 epochs
│   ├── best_model.bin
│   ├── manifest.json
│   └── rollout_10_steps.csv
└── stage5-3-extended/         # ResNet, 100 sims, 10 epochs
    ├── best_model.bin         # Best model so far
    ├── manifest.json
    └── rollout_10_steps.csv
```

### Git History (Stage 5)
```
6f1f5c8  Stage 5.1-5.2 (Dataset + ResNet)
6c3236b  Generic model support
4fb6548  Documentation update
2825328  Stage 5.3 infrastructure
c1a40ea  Stage 5.4 foundation
a0352be  Stage 5.1-5.3 complete docs
d728ae1  Doctest fixes
```

---

## 🎓 Lessons Learned

### Technical Lessons

1. **Data Quality >> Quantity (for drift)**
   - More data improves accuracy significantly
   - But doesn't address systematic drift issue
   - Training strategy is the bottleneck

2. **Architecture Shows Diminishing Returns**
   - MLP 5K → ResNet 76K: 1.8x improvement
   - But 14x parameters → only marginal drift change
   - Skip connections help but aren't sufficient

3. **1-step ≠ Multi-step Performance**
   - Perfect 1-step doesn't guarantee low drift
   - Need explicit multi-step training

4. **Early Convergence Isn't Overtraining**
   - 2-3 epochs convergence is real learning
   - Extended training (10 epochs) helps but marginally
   - Suggests optimization landscape is smooth

### Research Insights

1. **Teacher Forcing Problem**
   - Standard ML practice for sequential prediction
   - Works well for 1-step
   - Fails for multi-step due to distribution shift

2. **Error Accumulation**
   - Small per-step errors (0.005m)
   - Compound to large drift (10x)
   - Exponential growth in some regions

3. **Model Capacity Is Sufficient**
   - 76K parameters can fit the data well
   - Problem is training objective, not model size

4. **Systematic Approach Works**
   - Each stage provided clear insights
   - Controlled experiments isolated variables
   - Led to root cause identification

---

## 📋 Completed Stages

### ✅ Stage 0: System Setup
- macOS M2 verified
- Rust 1.99.1, Blender 5.2.2 LTS
- SSD configured (ExFAT, CARGO_TARGET_DIR)

### ✅ Stage 1: Cargo Workspace
- Modular architecture
- 39 initial tests

### ✅ Stage 2: Blender Smoke Test
- 10 simulations × 120 frames
- Run ID system with manifests
- Analytic free-fall physics

### ✅ Stage 3: Polars/Parquet Pipeline
- JSONL → Parquet conversion
- Simulation-based splits (70/20/10)
- Feature extraction (13 inputs, 6 targets)
- Normalization (train stats only)

### ✅ Stage 4: ML Training & Evaluation
- PhysicsMLP (13→64→64→6)
- Training loop with early stopping
- Physics metrics evaluation
- Multi-step rollout testing
- ADR-0004: Reproducible experiments

### ✅ Stage 5.1: Larger Dataset
- 100 simulations (10x increase)
- Diverse initial conditions
- 8,330 training samples

### ✅ Stage 5.2: ResNet Architecture
- PhysicsResNet (76,486 params)
- Skip connections
- Generic model system

### ✅ Stage 5.3: Training Enhancements
- LR schedulers (Cosine, Step)
- Extended training configs
- 10-epoch training

### 🔄 Stage 5.4: Multi-step Training
- **Status**: Foundation complete, core TODO
- **Priority**: Critical for drift reduction
- **Effort**: 6-8 hours estimated

---

## 🎯 Next Steps

### Immediate (Stage 5.4 Core)

1. **Implement Autodiff Rollout Training**
   - Gradient preservation through recursive predictions
   - Sequence batch handling
   - Test on 3-step rollouts first

2. **Curriculum Learning**
   - Phase 1: 1-step (baseline)
   - Phase 2: 3-step rollouts (100 epochs)
   - Phase 3: 5-step rollouts (100 epochs)
   - Phase 4: 10-step rollouts (200 epochs)

3. **Evaluation**
   - Compare all phases
   - Target: drift <3x
   - Document results

### Future Stages (if 5.4 successful)

**Stage 6**: Real Physics Integration
- Replace analytic with Blender rigid-body
- Test on realistic scenarios
- Validate against physical experiments

**Stage 7**: Interactive Demo
- Real-time prediction visualization
- User-controlled parameters
- Performance optimization

**Stage 8**: Publication & Deployment
- Research paper
- Open-source release
- Benchmark suite

---

## 📊 Project Health

**Code Quality:**
- ✅ 80 tests passing (100% success rate)
- ✅ Modular architecture (6 crates)
- ✅ Comprehensive documentation (5 ADRs)
- ✅ Git history (clean commits, no force pushes)

**Research Progress:**
- ✅ Clear problem identification (drift from teacher forcing)
- ✅ Systematic experimentation (controlled variables)
- ✅ Reproducible results (manifests with SHA-256)
- ✅ Path forward defined (multi-step training)

**Technical Debt:**
- ⚠️ Some unused code (RolloutWindow struct)
- ⚠️ Manual manifest editing needed (training interruption)
- ✅ No major architectural issues

---

## 🔗 References

**Core Documentation:**
- `README.md`: Project overview and getting started
- `PROJECT_STATUS.md`: Current status and next steps
- `PROJECT_SUMMARY.md`: This file - complete summary
- `docs/adr/`: Architecture Decision Records (5 ADRs)

**Key ADRs:**
- ADR-0003: Feature Engineering (13 inputs, 6 targets)
- ADR-0004: Reproducible Experiments (manifests, SHA-256)
- ADR-0005: Multi-step Training for Drift Reduction

**Research Reports:**
- Stage 4 Final Report
- Stage 5.1-5.2 Analysis
- Stage 5 Complete Summary

---

*Last Updated: November 8, 2026*  
*Next Review: After Stage 5.4 implementation*  
*Status: Active Development - Stage 5 (75% complete)*
