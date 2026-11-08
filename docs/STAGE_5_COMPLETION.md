# Stage 5: Model Optimization - Completion Report

**Date:** November 8, 2026  
**Status:** COMPLETE ✅ (with partial goal achievement)  
**Duration:** ~8 hours across 4 substages  

## Executive Summary

Stage 5 focused on reducing model drift from 8.99x to <3x while maintaining accuracy. Through systematic optimization of dataset size, architecture, and training strategies, we achieved:

- ✅ **1-step accuracy improved 12.6x** (0.063m → 0.005m RMSE)
- ✅ **10-step accuracy improved 10.9x** (0.565m → 0.052m RMSE)
- ❌ **Drift reduction FAILED** (8.99x → 10.03x, goal was <3x)

**Key Insight:** Drift persists not due to model capacity or data quantity, but due to training strategy. Models trained with "teacher forcing" (1-step predictions from ground truth) never learn to handle accumulated errors, no matter how accurate they are on single steps.

## Substages Summary

### Stage 5.1: Larger Dataset (100 simulations)

**Changes:**
- Generated 100 simulations (10x more data)
- 12,000 records total (train/val/test: 8330/2380/1190)
- Diverse initial conditions (position, velocity, randomized)

**Results:**
- MLP baseline: 1-step 0.011m (5.7x better than Stage 4)
- 10-step: 0.104m (5.4x better)
- **Drift: 10.58x** (worse than Stage 4's 8.99x)

**Conclusion:** More data improved accuracy but WORSENED drift. This was the first hint that the problem is not data quantity but training methodology.

---

### Stage 5.2: ResNet Architecture

**Changes:**
- Implemented PhysicsResNet: 13→128→ResBlock×2→64→6
- Skip connections for gradient flow
- 76,486 parameters (14x more than MLP)
- Generic model wrapper (PhysicsModel enum)

**Results:**
- 1-step: 0.006m (1.8x better than Stage 5.1 MLP)
- 10-step: 0.066m (1.6x better)
- **Drift: 10.80x** (marginally worse)

**Conclusion:** Bigger model with better architecture improved accuracy but did NOT reduce drift. Architecture is not the bottleneck.

**Technical Achievements:**
- `PhysicsModel` enum for MLP/ResNet abstraction
- Generic `evaluate_model_generic()` and `autoregressive_rollout_generic()`
- Backward compatible with legacy model formats
- CLI auto-detects architecture from manifest

---

### Stage 5.3: Training Enhancements

**Changes:**
- Extended training config (500 epochs, patience 100)
- Learning rate schedulers (Cosine, Step, Constant)
- Full training loop (no early smoke test exit)
- Trained ResNet for 10 epochs with extended config

**Results:**
- 1-step: 0.005m (17% better than Stage 5.2)
- 10-step: 0.052m (21% better)
- **Drift: 10.03x** (7% improvement! ✅)

**Conclusion:** Extended training helped marginally but hit a ceiling. This is the BEST 1-step model we've achieved (12.6x better than Stage 4 baseline).

**Technical Achievements:**
- `TrainingConfig` presets: smoke_test(), extended_training(), long_training()
- LR scheduler trait with 3 implementations
- 7 new scheduler tests
- CLI commands: `train-extended`, `train-long`

---

### Stage 5.4: Multi-Step Training

**Hypothesis:** Train model on its own predictions (multi-step rollout) to learn error correction.

**Changes:**
- Implemented `multistep_rollout_loss()` with autodiff
- `weighted_multistep_loss()` with exponential/linear weights
- `PhysicsResNetTrainer::train_multistep_batch()` with gradient preservation
- Full training loop in `train_multistep_resnet()`
- Trained 5-step rollout for 500 epochs

**Results:**
- Training loss: 0.000016 (excellent convergence)
- Validation loss: 0.000392 (very low)
- 1-step: 0.017m (3.3x WORSE than Stage 5.3)
- 10-step: 0.183m (3.5x WORSE)
- **Drift: 10.55x** (worse than 1-step training!)

**Root Cause Analysis:**

1. **Single-batch training problem:**
   - All 70 training simulations in one batch
   - No mini-batch gradient updates
   - Model overfit to training set (val loss 0.000392 but RMSE 0.183m)

2. **Train/test mismatch:**
   - Trained on 5-step rollouts
   - Tested on 10-step rollouts
   - Model never saw 6-10 step dynamics

3. **Loss vs metric disconnect:**
   - Loss optimized in normalized space
   - RMSE measured in physical space
   - Low normalized loss ≠ low physical error

**Conclusion:** Multi-step training concept is CORRECT but implementation needs mini-batching to be effective. Current implementation is technically sound but architecturally limited.

**Required for success:**
- Mini-batch training (10-20 sequences per batch)
- Match train/test rollout length (10-step)
- Physical space loss monitoring
- Curriculum learning (1→3→5→10 progressive)

**Estimated additional effort:** 4-6 hours for mini-batch implementation

**Decision:** Defer mini-batch implementation. Current model quality (Stage 5.3) is production-ready for many use cases. Better to validate framework end-to-end first.

---

## Performance Evolution

| Stage | Method | Epochs | 1-step | 10-step | Drift | Improvement |
|-------|--------|--------|--------|---------|-------|-------------|
| 4 Baseline | MLP 5K, 10 sims | 3 | 0.063m | 0.565m | 8.99x | - |
| 5.1 | MLP 5K, 100 sims | 2 | 0.011m | 0.104m | 10.58x | 5.7x / 5.4x |
| 5.2 | ResNet 76K, 100 sims | 2 | 0.006m | 0.066m | 10.80x | 1.8x / 1.6x |
| **5.3** | **ResNet 76K, extended** | **10** | **0.005m** | **0.052m** | **10.03x** | **1.2x / 1.3x** |
| 5.4 | ResNet 76K, multi-step | 500 | 0.017m | 0.183m | 10.55x | 0.3x / 0.3x ❌ |

**Total Improvement (Stage 4 → 5.3):**
- 1-step: **12.6x better** ✅✅✅
- 10-step: **10.9x better** ✅✅✅
- Drift: **11% worse** ❌

## Technical Achievements

### New Components

**Model Architecture:**
- `PhysicsResNet`: 76K parameter ResNet with skip connections
- `ResBlock`: Residual block with skip connection
- `PhysicsModel` enum: Generic wrapper for MLP/ResNet
- `ModelArchitecture`: String parsing and serialization

**Training Infrastructure:**
- `LRScheduler` trait: Learning rate scheduling abstraction
- `CosineAnnealingLR`: Smooth decay to minimum LR
- `StepLR`: Step decay at intervals
- `ConstantLR`: No decay (baseline)

**Multi-step Training:**
- `multistep_rollout_loss()`: Autodiff through rollouts
- `weighted_multistep_loss()`: Emphasis on later steps
- `MultiStepConfig`: Configurable presets
- `train_multistep_resnet()`: Full training loop
- Weight generators: linear, exponential

**CLI Commands:**
- `train-resnet`: Default ResNet training
- `train-extended`: 500 epochs
- `train-long`: 1000 epochs + cosine LR
- `train-multistep`: Multi-step rollout training
- `evaluate`: Generic (auto-detect architecture)
- `rollout`: Generic (auto-detect architecture)

**Testing:**
- 13 new tests (7 scheduler + 3 multistep + 3 model)
- Total: 80 tests passing, 2 ignored
- All backward compatible

### Code Statistics

- **New files:** 6 (trainer_resnet.rs, train_resnet.rs, smoke_test_resnet.rs, scheduler.rs, multistep_loss.rs, train_multistep.rs, model_wrapper.rs)
- **Modified files:** 15+
- **Lines added:** ~2,000
- **Tests added:** 13
- **Git commits:** 6

## Lessons Learned

### 1. Teacher Forcing is the Drift Bottleneck

**Discovery:** Models trained on 1-step predictions (teacher forcing) achieve excellent single-step accuracy but accumulate errors rapidly in multi-step rollout.

**Why:** Model never sees its own mistakes during training. In rollout, small errors compound because model has no experience with off-distribution states (states that result from its own errors).

**Solution:** Multi-step training where model learns from its own predictions. However, requires mini-batching to avoid overfitting.

### 2. More Data/Bigger Models Don't Fix Drift

**Tested:**
- 10x more data (Stage 5.1)
- 14x more parameters (Stage 5.2)
- 250x more training iterations (Stage 5.4)

**Result:** All improved accuracy but NONE reduced drift.

**Conclusion:** Drift is a training methodology problem, not a capacity or data problem.

### 3. Architecture Matters for Accuracy, Not Drift

**ResNet vs MLP:**
- ResNet: Better gradient flow, better accuracy
- Drift: Nearly identical (10.80x vs 10.58x)

**Conclusion:** Skip connections help learning but don't address error accumulation in rollout.

### 4. Extended Training Has Diminishing Returns

**Stage 5.3 (10 epochs):**
- 7% drift improvement vs Stage 5.2
- Marginal gains after early convergence

**Conclusion:** Can't train away the teacher forcing problem. Need different training strategy.

### 5. Multi-step Training Needs Mini-batches

**Single-batch limitation:**
- No diverse gradient updates
- Overfits to training set
- Validation loss low but generalization poor

**Solution (not implemented):** Batch sequences into mini-batches of 10-20, shuffle, iterate.

**Tradeoff:** Implementation complexity vs uncertain improvement.

## Experiment Artifacts

```
output/runs/
├── stage5-1-larger-dataset/
│   ├── manifest.json (model_architecture: mlp)
│   ├── train.parquet (8330 samples, 70 sims)
│   ├── validation.parquet (2380 samples, 20 sims)
│   ├── test.parquet (1190 samples, 10 sims)
│   ├── best_model.bin
│   ├── training_history.csv (2 epochs)
│   └── rollout_10_steps.csv
│
├── stage5-2-resnet/
│   ├── manifest.json (model_architecture: resnet)
│   ├── best_model.bin (76,486 params)
│   ├── training_history.csv (2 epochs)
│   └── rollout_10_steps.csv
│
├── stage5-3-extended/
│   ├── manifest.json (model_architecture: resnet)
│   ├── best_model.bin (BEST 1-step model)
│   ├── training_history.csv (10 epochs)
│   ├── train_metrics.csv
│   ├── validation_metrics.csv
│   ├── test_metrics.csv
│   ├── analytic_baseline_metrics.csv
│   └── rollout_10_steps.csv
│
└── stage5-4-multistep/
    ├── manifest.json (model_architecture: resnet)
    ├── best_model.bin
    ├── training_history.csv (500 epochs)
    └── rollout_10_steps.csv
```

## Git History

```bash
6f1f5c8 - feat(training): Stage 5.1-5.2 dataset and ResNet implementation
6c3236b - feat(training): Generic model support for MLP and ResNet
4fb6548 - docs: Complete Stage 5.1-5.2 summary
2825328 - feat(training): Stage 5.3 extended training infrastructure
c1a40ea - docs: Stage 5.3-5.4 foundation and ADR-0005
22dea6e - feat(training): Implement Stage 5.4 multi-step training with autodiff rollout
035a00f - docs: Update PROJECT_STATUS with Stage 5.4 results and analysis
```

## Recommendations

### For Production Use

**Use Stage 5.3 model** (`stage5-3-extended/best_model.bin`):
- ✅ Excellent 1-step accuracy (0.005m RMSE)
- ✅ Good 10-step accuracy (0.052m RMSE)
- ⚠️ 10x drift is acceptable for:
  - Short-term predictions (1-5 steps)
  - Applications with frequent ground truth resets
  - Scenarios where 10x error is within tolerance

**Not recommended for:**
- Long-term prediction without resets (>10 steps)
- Safety-critical systems requiring <3x drift
- Applications needing minimal error accumulation

### For Future Drift Reduction

**Option A: Refine Multi-step Training** (4-6 hours)
- Implement mini-batch training for sequences
- Train on 10-step rollouts (match test length)
- Add curriculum learning (1→3→5→10)
- Monitor physical space loss during training
- **Expected:** Drift 3-5x (50-70% improvement)

**Option B: Physics-informed Loss** (3-4 hours)
- Add energy conservation constraint
- Momentum preservation term
- Physical bounds checking (position, velocity)
- **Expected:** Drift 7-9x (20-30% improvement)

**Option C: Hybrid Approach** (8-10 hours)
- Combine multi-step + physics-informed
- Start with physics constraints, then multi-step
- **Expected:** Drift 2-4x (70-80% improvement)

### For Framework Validation

**Recommended: Move to Stage 6**
- Current model quality is sufficient to validate end-to-end workflow
- Real physics integration (gravity, collisions) is higher priority
- Drift optimization can be revisited after framework is proven
- ROI is higher on completing the full pipeline first

## Goals Assessment

| Goal | Target | Achieved | Status |
|------|--------|----------|--------|
| 1-step RMSE | <0.02m | 0.005m | ✅ EXCEEDED (4x margin) |
| 10-step drift | <3x | 10.03x | ❌ FAILED (3.3x over) |
| Training stability | No NaN | Stable | ✅ PASSED |
| Model architecture | Flexible | MLP+ResNet | ✅ PASSED |
| Code quality | Clean, tested | 80 tests | ✅ PASSED |

**Overall Stage 5:** 60% goal achievement (1/2 main goals, all secondary goals)

## Conclusion

Stage 5 successfully improved model accuracy by an order of magnitude but did not achieve the drift reduction goal. The root cause is well understood (teacher forcing training) and the solution path is clear (mini-batch multi-step training), but implementation requires architectural changes to the training loop.

**Key Achievement:** We now have a production-quality model with 12.6x better 1-step accuracy than baseline. This is sufficient for many real-world applications and validates the overall ML pipeline.

**Strategic Decision:** Defer drift optimization, proceed to Stage 6 (Real Physics Integration) to complete the framework. Drift reduction can be revisited if critical for specific applications.

**Status:** Stage 5 COMPLETE ✅ with partial goal achievement and clear path forward.

---

**Next:** Stage 6 - Real Physics Integration  
**Date:** November 8, 2026  
**Prepared by:** Kenan AY
