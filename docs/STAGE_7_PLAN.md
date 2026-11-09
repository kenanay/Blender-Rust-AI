# Stage 7 Plan: Advanced Training & Optimization

**Goal:** Reduce multi-step prediction drift and improve long-horizon accuracy  
**Target:** Drift factor <5x @ 10-step (stretch: <3x), <15x @ 30-step  
**Current Baseline:** 9.2x @ 10-step, 26.8x @ 30-step (Stage 6 hybrid)

## Stage 7.1: Multi-Step Rollout Training

### Problem Analysis

**Current Issue:**
- Model trained on 1-step predictions (supervised learning)
- At inference, uses own predictions autoregressively
- Distribution shift: training (ground truth) ≠ inference (model predictions)
- Result: Errors compound → 9.2x drift @ 10 steps

**Root Cause:** Exposure Bias
```
Training Time:     state[t] → model → Δ → compare with target[t+1]
                   (always use ground truth state[t])

Inference Time:    state[0] → model → Δ → state[1]
                   state[1] → model → Δ → state[2]  ← state[1] has errors!
                   state[2] → model → Δ → state[3]  ← errors compound!
```

### Solution: Multi-Step Rollout Training

**Idea:** Train model to predict from its own predictions, not just ground truth.

**Architecture:**
```
Training Loop:
  1. Sample batch of initial states [batch, 13]
  2. Rollout K steps autoregressively (model predicts, uses own output)
  3. Compare trajectory with ground truth [batch, K, 13]
  4. Compute loss over all K steps (weighted by recency)
  5. Backpropagate through entire rollout (autodiff!)
  6. Update model parameters
```

**Key Difference from Stage 5.4:**
- Stage 5.4: Single batch rollout (batch=1) → unstable gradients
- Stage 7.1: Mini-batch rollout (batch=32-128) → stable, efficient gradients

### Implementation Plan

#### 7.1.1 Multi-Step Data Loader ✅ (Already exists from Stage 5.4)
**Status:** Complete - `load_rollout_data()` already implemented

**Files:**
- `crates/training/src/rollout.rs` - load_rollout_windows()
- Returns: initial_states [N, 13], trajectories [N, K, 13], lengths

#### 7.1.2 Mini-Batch Multi-Step Loss Function

**Implement:**
```rust
pub fn multistep_rollout_loss(
    model: &PhysicsModel,
    initial_states: Tensor<2>,      // [batch, 13]
    ground_truth_trajs: Tensor<3>,  // [batch, K, 13]
    scales: RolloutScales,
    num_rollout_steps: usize,       // K (e.g., 3-5)
    weight_scheme: WeightScheme,    // Linear, Exponential, Uniform
) -> Tensor<1> {
    // Rollout K steps (autoregressive, differentiable)
    let mut states = vec![initial_states];
    for step in 0..num_rollout_steps {
        let delta = model.forward(states[step].clone());
        let next_state = apply_delta(states[step].clone(), delta, scales);
        states.push(next_state);
    }
    
    // Compute weighted loss over trajectory
    let mut total_loss = Tensor::zeros([1], device);
    let weights = compute_weights(num_rollout_steps, weight_scheme);
    for step in 0..num_rollout_steps {
        let predicted = states[step + 1].clone();
        let target = ground_truth_trajs.slice([.., step, ..]);
        let step_loss = mse_loss(predicted, target);
        total_loss = total_loss + step_loss * weights[step];
    }
    
    total_loss / num_rollout_steps as f32
}
```

**Weight Schemes:**
- Uniform: [1, 1, 1, 1, 1] - all steps equal
- Linear: [1, 2, 3, 4, 5] - prioritize later steps
- Exponential: [1, 1.5, 2.25, 3.38, 5.06] - exponentially weight future

**Why Weighted Loss?**
- Later steps are harder (compounding errors)
- Want model to prioritize long-horizon accuracy
- Exponential weighting matches inference dynamics

#### 7.1.3 Multi-Step Training Loop

**Update `PhysicsTrainer::train_multistep()`:**
```rust
impl PhysicsTrainer {
    pub fn train_multistep(
        &mut self,
        train_data: (Tensor<2>, Tensor<3>),
        val_data: (Tensor<2>, Tensor<3>),
        config: &TrainingConfig,
        scales: RolloutScales,
    ) -> Result<TrainingHistory> {
        let (train_initial, train_trajs) = train_data;
        let (val_initial, val_trajs) = val_data;
        
        let rollout_steps = config.multistep_rollout_length; // e.g., 3-5
        let batch_size = config.batch_size; // e.g., 32-128
        
        for epoch in 0..config.epochs {
            // Mini-batch training
            let num_batches = train_initial.dims()[0] / batch_size;
            let mut epoch_loss = 0.0;
            
            for batch_idx in 0..num_batches {
                let start = batch_idx * batch_size;
                let end = start + batch_size;
                
                let batch_initial = train_initial.slice([start..end, ..]);
                let batch_trajs = train_trajs.slice([start..end, .., ..]);
                
                // Multi-step rollout with autodiff
                let loss = multistep_rollout_loss(
                    &self.model,
                    batch_initial,
                    batch_trajs,
                    scales,
                    rollout_steps,
                    config.multistep_weight_scheme,
                );
                
                // Backprop through entire rollout
                self.optimizer.zero_grad();
                loss.backward();
                self.optimizer.step();
                
                epoch_loss += loss.into_scalar();
            }
            
            // Validation (standard 1-step for speed)
            let val_loss = self.evaluate_loss(val_initial, val_trajs);
            
            // Log and checkpoint
            println!("Epoch {}: train={:.6}, val={:.6}", 
                     epoch, epoch_loss / num_batches, val_loss);
        }
    }
}
```

**Key Features:**
- Mini-batch processing (32-128 samples) for stable gradients
- Autodiff through entire K-step rollout (Burn handles this!)
- Weighted loss (prioritize later steps)
- Validation still uses 1-step (faster, good proxy)

#### 7.1.4 Training Configuration

**Add to `TrainingConfig`:**
```rust
pub struct TrainingConfig {
    // ... existing fields ...
    
    // Multi-step training settings
    pub multistep_rollout_length: usize,  // e.g., 3, 5
    pub multistep_weight_scheme: WeightScheme,
    pub multistep_batch_size: usize,      // may differ from 1-step batch
}

impl TrainingConfig {
    pub fn multistep_collision() -> Self {
        Self {
            epochs: 30,
            batch_size: 64,  // larger batch for stability
            learning_rate: 5e-4,  // lower LR (rollout is harder)
            multistep_rollout_length: 5,
            multistep_weight_scheme: WeightScheme::Exponential(1.5),
            scheduler: SchedulerConfig::Cosine { min_lr: 1e-5 },
            early_stopping: EarlyStoppingConfig {
                patience: 10,
                min_delta: 1e-5,
            },
            model_architecture: ModelArchitecture::ResNet,
        }
    }
}
```

#### 7.1.5 CLI Integration

**Add `train-multistep` command:**
```bash
cargo run --release --bin physics-ai-cli -- train-multistep <run_dir>

Options:
  --rollout-steps N    Number of rollout steps (default: 5)
  --weight-scheme S    uniform|linear|exponential (default: exponential)
  --batch-size N       Batch size (default: 64)
  --epochs N           Epochs (default: 30)
```

**Update manifest:**
- Record `training_mode: "multistep_rollout"`
- Record `multistep_rollout_length: 5`
- Record `weight_scheme: "exponential"`

### Expected Results

**Conservative Estimate (K=3 rollout):**
- 10-step drift: 9.2x → 6-7x (~30% improvement)
- 30-step drift: 26.8x → 18-20x (~30% improvement)

**Optimistic Estimate (K=5 rollout):**
- 10-step drift: 9.2x → 4-5x (~50% improvement)
- 30-step drift: 26.8x → 12-15x (~50% improvement)

**Stretch Goal (K=5 + tuning):**
- 10-step drift: 9.2x → <3x (>67% improvement)
- 30-step drift: 26.8x → <10x (>60% improvement)

### Implementation Checklist

- [ ] 7.1.1: Verify multi-step data loading works for batching
- [ ] 7.1.2: Implement `multistep_rollout_loss()` with autodiff
- [ ] 7.1.3: Add weight schemes (Uniform, Linear, Exponential)
- [ ] 7.1.4: Update `PhysicsTrainer::train_multistep()`
- [ ] 7.1.5: Add `TrainingConfig::multistep_collision()`
- [ ] 7.1.6: CLI `train-multistep` command
- [ ] 7.1.7: Train model with K=3 rollout (baseline)
- [ ] 7.1.8: Train model with K=5 rollout (target)
- [ ] 7.1.9: Compare drift: 1-step vs 3-step vs 5-step training
- [ ] 7.1.10: Hyperparameter tuning (LR, batch size, weight scheme)

### Risk Mitigation

**Risk 1: Training Instability**
- Symptom: Loss explodes or NaN
- Mitigation: Lower learning rate (5e-4 → 1e-4), gradient clipping
- Fallback: Reduce rollout length (5 → 3)

**Risk 2: Overfitting to Training Rollouts**
- Symptom: Training rollout error low, test rollout error high
- Mitigation: Add L2 regularization, dropout, reduce model capacity
- Validation: Monitor test rollout error, not just 1-step validation loss

**Risk 3: Memory Overflow (Long Rollouts)**
- Symptom: OOM errors with K > 5
- Mitigation: Reduce batch size (64 → 32), use gradient checkpointing
- Fallback: Train with K=3 instead of K=5

**Risk 4: Training Time Too Long**
- Symptom: >10 minutes per epoch on M2
- Mitigation: Use smaller training set (8k → 4k samples)
- Consideration: Multi-step training is inherently K× slower per epoch

### Success Metrics

**Primary:**
- 10-step drift <5x (required for success)
- 30-step drift <15x (required for success)

**Secondary:**
- 1-step accuracy preserved (RMSE within 10% of baseline)
- Training convergence (loss decreases smoothly)
- Test set generalization (test drift matches validation drift)

**Validation:**
- Compare pure ML vs hybrid with new model
- Ensure hybrid still eliminates penetrations (100% success)
- Measure accuracy/safety tradeoff

---

## Stage 7.2: Advanced Collision Geometry (Future)

### Scope
- Arbitrary triangle mesh collisions (not just ground plane)
- Broadphase detection (AABB trees)
- Object-object collision response

### Prerequisites
- Stage 7.1 complete (multi-step training validated)
- Multi-step drift <5x (ensures predictions are useful)

**Effort:** 2-3 days  
**Status:** Not started (requires 7.1 completion)

---

## Stage 7.3: Physics-Informed Loss (Future)

### Scope
- Soft energy conservation penalty in loss function
- Boundary distance penalty (discourage near-penetrations)
- Differentiable physics constraints

### Prerequisites
- Stage 7.1 complete (training infrastructure validated)

**Effort:** 1-2 days  
**Status:** Not started (requires 7.1 completion)

---

## Timeline Estimate

**Stage 7.1 (Multi-Step Training):**
- Implementation: 4-6 hours
- Training experiments: 2-4 hours (3 model variants)
- Evaluation & tuning: 2-3 hours
- Documentation: 1 hour
- **Total: 9-14 hours (~1-2 days)**

**Stage 7 Complete:**
- 7.1 + 7.2 + 7.3: 4-6 days total
- Critical path: 7.1 must complete first

---

## Resources Required

**Compute:**
- M2 Mac (sufficient for K=5 rollout training)
- Expect ~5-10 minutes per epoch (vs ~2 mins for 1-step)
- Total training time: ~2-5 hours (30 epochs × 5-10 min)

**Data:**
- Existing collision dataset (12k records) - sufficient
- May need longer sequences if K > 10 (future)

**Memory:**
- K=5 rollout: ~2-3 GB GPU memory (fits M2)
- K=10 rollout: ~5-6 GB (may need batch size reduction)

---

## Success Criteria

Stage 7.1 complete when:
1. ✅ Multi-step loss function implemented with autodiff
2. ✅ Training converges (loss decreases smoothly)
3. ✅ 10-step drift <5x (50% improvement over baseline)
4. ✅ Hybrid system still works (0 penetrations maintained)
5. ✅ Documentation and evaluation report complete

---

## Open Questions

1. **Optimal rollout length K?**
   - Too small (K=2-3): May not capture long-term dynamics
   - Too large (K=10+): Training instability, memory issues
   - **Hypothesis:** K=5 is sweet spot (test K=3,5,7)

2. **Best weight scheme?**
   - Uniform: Simple, balanced
   - Linear: Prioritizes future
   - Exponential: Matches compounding error dynamics
   - **Hypothesis:** Exponential works best (test all 3)

3. **Batch size tradeoff?**
   - Larger (128): More stable gradients, slower epochs
   - Smaller (32): Faster epochs, noisier gradients
   - **Hypothesis:** 64 is optimal (test 32, 64, 128)

4. **Learning rate sensitivity?**
   - Multi-step loss may need lower LR than 1-step
   - **Hypothesis:** 5e-4 (half of 1-step LR) works well

5. **Hybrid constraints during training?**
   - Should we apply physics constraints during rollout training?
   - Pro: Prevents compounding from invalid states
   - Con: Non-differentiable, may hide model weaknesses
   - **Decision:** No constraints during training (pure ML), only inference

---

## Next Steps

Starting with 7.1.1: Verify data loading infrastructure for mini-batch multi-step training.
