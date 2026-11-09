# Stage 7.2 Plan: Curriculum Learning for Multi-Step Training

**Goal:** Further reduce drift through progressive rollout training (K=3→5→7)  
**Current Baseline:** Stage 7.1 achieved 7.57x drift @ 10-step  
**Target:** <6x drift @ 10-step (20% additional improvement)  
**Expected Duration:** 6-8 hours

## Motivation

Stage 7.1 achieved 19% drift reduction with K=5 rollout training, but:
1. **Training on K=5, testing on K=10** - mismatch may limit effectiveness
2. **Single rollout length** - model never sees gradual progression
3. **Jump from K=1 to K=5** - potentially too large, unstable

**Curriculum Learning Hypothesis:** Progressive training (K=3→5→7) will:
- Build foundation with shorter rollouts (more stable)
- Gradually increase difficulty (smoother learning)
- Better generalize to K=10 test horizon
- Achieve lower final drift (<6x target)

## Curriculum Strategy

### Phase 1: K=3 Rollout (Foundation)
**Duration:** 20 epochs  
**Config:**
- Rollout steps: 3
- Batch size: 64
- Learning rate: 5e-4
- Weighted loss: Exponential (1.5)
- Patience: 10

**Goal:** Establish baseline multi-step capability
**Expected:** Model learns 3-step consistency, ~0.03 val loss

### Phase 2: K=5 Rollout (Intermediate)
**Duration:** 30 epochs  
**Config:**
- Rollout steps: 5
- Batch size: 64
- Learning rate: 3e-4 (lower - fine-tuning from K=3)
- Weighted loss: Exponential (1.5)
- Patience: 12

**Goal:** Extend to medium-term prediction
**Expected:** Model refines 5-step consistency, ~0.025 val loss

### Phase 3: K=7 Rollout (Advanced)
**Duration:** 40 epochs  
**Config:**
- Rollout steps: 7
- Batch size: 48 (lower for memory)
- Learning rate: 2e-4 (lowest - fine-tuning from K=5)
- Weighted loss: Exponential (1.5)
- Patience: 15

**Goal:** Master longer-term prediction
**Expected:** Model achieves 7-step consistency, ~0.020 val loss

## Implementation Plan

### 7.2.1: Add Curriculum Training Function

**New Function in `train_multistep.rs`:**
```rust
pub fn train_multistep_curriculum(
    train_parquet: impl AsRef<Path>,
    val_parquet: impl AsRef<Path>,
    stats_path: impl AsRef<Path>,
    device: Device,
    base_config: TrainingConfig,
    rollout_schedule: Vec<(usize, usize)>,  // (rollout_steps, epochs)
    model_save_path: Option<impl AsRef<Path>>,
) -> Result<Vec<TrainingMetrics>> {
    // Load data
    // Initialize trainer
    
    let mut cumulative_history = Vec::new();
    let mut model_state = None;
    
    for (phase_idx, (rollout_steps, phase_epochs)) in rollout_schedule.iter().enumerate() {
        println!("\n=== Curriculum Phase {} ===", phase_idx + 1);
        println!("Rollout Steps: {}", rollout_steps);
        println!("Phase Epochs: {}", phase_epochs);
        
        // Load rollout data for this phase
        let (train_initial, train_seqs, _) = load_rollout_data(&train_parquet, &device, *rollout_steps)?;
        let (val_initial, val_seqs, _) = load_rollout_data(&val_parquet, &device, *rollout_steps)?;
        
        // Initialize or restore model
        if let Some(state) = model_state.take() {
            trainer.model = state;  // Continue from previous phase
        }
        
        // Train this phase
        for epoch in 0..phase_epochs {
            // ... training loop ...
        }
        
        // Save model state for next phase
        model_state = Some(trainer.model.clone());
        
        // Append to history
        cumulative_history.extend(phase_history);
    }
    
    Ok(cumulative_history)
}
```

**Key Features:**
- Sequential phase execution
- Model state transfer between phases
- Per-phase data loading (different rollout lengths)
- Cumulative history tracking
- Adaptive learning rate per phase

### 7.2.2: Add Curriculum Config

**New Config in `train_multistep.rs`:**
```rust
impl MultiStepConfig {
    pub fn stage7_curriculum() -> Vec<(usize, usize, f32)> {
        // (rollout_steps, epochs, learning_rate)
        vec![
            (3, 20, 5e-4),  // Phase 1: Foundation
            (5, 30, 3e-4),  // Phase 2: Intermediate
            (7, 40, 2e-4),  // Phase 3: Advanced
        ]
    }
    
    pub fn stage7_curriculum_fast() -> Vec<(usize, usize, f32)> {
        // Quick validation (3h vs 6h)
        vec![
            (3, 15, 5e-4),
            (5, 20, 3e-4),
            (7, 25, 2e-4),
        ]
    }
}
```

### 7.2.3: CLI Integration

**Add `train-curriculum` Command:**
```bash
cargo run --release --bin physics-ai-cli -- train-curriculum <run_dir> [--fast]

Options:
  --fast    Use faster curriculum (60 epochs vs 90 epochs)
```

**Implementation in `apps/cli/src/main.rs`:**
```rust
"train-curriculum" => {
    let fast = args.get(3).map(|s| s == "--fast").unwrap_or(false);
    train_curriculum_command(args.get(2).map(Path::new), fast)
}
```

### 7.2.4: Evaluation & Comparison

After training, evaluate on multiple horizons:
```bash
# Rollout suite (10/30/60 steps)
cargo run --release --bin physics-ai-cli -- rollout-suite \
    output/runs/stage7-2-curriculum/best_model.bin

# Compare with Stage 7.1
python3 scripts/compare_models.py \
    output/runs/stage7-1-multistep/best_model.bin \
    output/runs/stage7-2-curriculum/best_model.bin
```

## Expected Results

### Conservative Estimate
- 10-step drift: 7.57x → **6.5x** (14% improvement over Stage 7.1)
- 30-step drift: 21.74x → **18.5x** (15% improvement)
- 1-step RMSE: ~0.035m (slightly worse - acceptable tradeoff)

### Optimistic Estimate
- 10-step drift: 7.57x → **5.5x** (27% improvement, meet <6x goal!)
- 30-step drift: 21.74x → **15.0x** (31% improvement)
- Energy conservation: Further improved (29% → 20% increase-windows)

### Hybrid Mode Results
- Penetrations: **0 / 37,600** (maintained - always works!)
- Max error: ~0.55m (improved from 0.594m)
- Energy: ~20% increase-windows (best ever)

## Success Criteria

**Must Have:**
- ✅ Training completes all 3 phases
- ✅ Model converges in each phase (loss decreases)
- ✅ 10-step drift < 7x (any improvement)
- ✅ Hybrid safety maintained (0 penetrations)

**Should Have:**
- 🎯 10-step drift < 6x (meet goal)
- 🎯 30-step drift < 18x
- 🎯 Smoother training curve (no catastrophic forgetting)

**Stretch Goals:**
- 🚀 10-step drift < 5x
- 🚀 60-step drift < 30x (currently untested)
- 🚀 Energy increase < 20%

## Risk Assessment

### Risk 1: Catastrophic Forgetting
**Symptom:** Model forgets K=3 skills when training on K=7  
**Probability:** Low (progressive difficulty should prevent)  
**Mitigation:** 
- Save model after each phase
- If K=7 degrades, use K=5 model instead
- Consider mixed-batch training (sample from multiple rollout lengths)

### Risk 2: Training Time Explosion
**Symptom:** 90 epochs × 7-step rollout = very slow  
**Probability:** Medium (7-step is 40% slower than 5-step)  
**Mitigation:**
- Use `--fast` mode (60 epochs)
- Reduce batch size if memory constrained
- Monitor and early-stop aggressive phases

### Risk 3: Diminishing Returns
**Symptom:** K=7 doesn't improve over K=5  
**Probability:** Medium (may hit fundamental limits)  
**Mitigation:**
- Evaluate after K=5 phase - stop if no improvement
- Consider K=10 training instead of K=7
- Accept K=5 as optimal

### Risk 4: 1-Step Degradation Too Severe
**Symptom:** 1-step RMSE > 0.05m (3× worse than baseline)  
**Probability:** Low (K=3 foundation should preserve some 1-step capability)  
**Mitigation:**
- Keep Stage 7.1 model for 1-step applications
- Document tradeoff clearly
- Consider dual-objective loss (weighted 1-step + K-step)

## Timeline

### Phase-by-Phase Breakdown

**Phase 1: K=3 Training**
- Data loading: 5 minutes
- Training (20 epochs × ~8 min): ~2.5 hours
- Evaluation: 10 minutes
- **Total:** ~3 hours

**Phase 2: K=5 Training**
- Data loading: 5 minutes
- Training (30 epochs × ~10 min): ~5 hours
- Evaluation: 10 minutes
- **Total:** ~5.5 hours

**Phase 3: K=7 Training**
- Data loading: 5 minutes
- Training (40 epochs × ~12 min): ~8 hours
- Evaluation: 15 minutes
- **Total:** ~8.5 hours

**Full Curriculum (90 epochs):** ~17 hours  
**Fast Curriculum (60 epochs, --fast):** ~11 hours

**Recommendation:** Start with `--fast` mode (11h), upgrade to full if needed.

## Alternative Strategies

### Option A: Larger Steps (K=3→7→10)
**Pros:** Faster (2 phases), directly optimizes for K=10  
**Cons:** Larger jumps may be unstable, skip K=5 validation

### Option B: Finer Steps (K=3→4→5→6→7)
**Pros:** Smoother progression, less forgetting risk  
**Cons:** 5 phases = very slow (~25 hours), diminishing returns

### Option C: Mixed-Batch Training
**Pros:** No forgetting, sees all rollout lengths  
**Cons:** Complex implementation, unclear optimal sampling ratio

**Decision:** Stick with K=3→5→7 (recommended in STAGE_7_PLAN.md)

## Documentation Plan

**During Training:**
- Log cumulative history CSV (phase boundaries marked)
- Save model checkpoints per phase
- Record phase-specific metrics

**After Completion:**
- STAGE_7_2_RESULTS.md (comprehensive analysis)
- Update STAGE_7_PLAN.md with findings
- Compare with Stage 7.1 (drift curves, energy, stability)

## Next Steps After 7.2

**If Successful (<6x drift achieved):**
- Mark Stage 7 complete (100%)
- Move to Stage 8 (extensions) or finalize project
- Publish results (hybrid + curriculum = production-ready)

**If Unsuccessful (>6x drift):**
- Analyze failure mode (forgetting? insufficient capacity? K=7 too far?)
- Try Option A (K=3→7→10) or Option C (mixed-batch)
- Consider Stage 7.3 (physics-informed loss) as alternative

**If Neutral (~7x drift, no improvement):**
- Accept K=5 as optimal for this architecture
- Focus on Stage 7.3 (physics-informed loss) for orthogonal improvement
- Or finalize with Stage 7.1 as best model

---

**Status:** Ready to implement  
**Next Action:** Code curriculum training function, then start 3-phase training  
**Estimated Completion:** November 10, 2026 (11-17 hours from start)
