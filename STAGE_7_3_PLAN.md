# Stage 7.3: Direct K=10 Multi-Step Training

## Motivasyon

Stage 7.2 curriculum learning (K=3→5→7) bekleneni vermedi:
- Pure ML drift: 8.05x @ 10-step (hedef <6x)
- Stage 7.1 (K=5)'ten %6 kötü
- 1-step accuracy iyileşti (%7) ama rollout stability düştü

**Hipotez**: Curriculum'un eklediği complexity faydasından çok zarar verdi. Direct K=10 exposure daha etkili olabilir.

## Stage 7.2 Post-Mortem

### Ne İyi Gitti?
✅ 1-step RMSE: 0.028m (Stage 7.1: 0.030m, %6.7 iyileşme)
✅ Val loss: 0.0211 (Stage 7.1: 0.0226, %6.6 iyileşme)
✅ Penetrations: 188 (Stage 7.1: 270, %30 azalma)
✅ Convergence: 3 faz smooth geçiş yaptı

### Ne Kötü Gitti?
❌ 10-step drift: 8.05x (Stage 7.1: 7.57x, %6.3 kötü)
❌ 30-step drift: 24.46x (Stage 7.1: 21.74x, %12.5 kötü)
❌ Rollout stability: K=7'ye rağmen K=5'ten kötü
❌ Target: <6x drift'e ulaşılamadı

### Neden Başarısız Oldu?
1. **K=7 yeterli değil**: 10-step için K=10+ gerekiyor
2. **Progressive transfer zararı**: Her faz başında model "unutuyor"
3. **Fast mode yetersiz**: 60 epoch çok kısa (K=10 için 80+ gerek)
4. **Batch size çok büyük**: 48-64 batch noise ekliyor, 32-40 ideal

### Önemli Bulgu: 1-Step vs Multi-Step Tradeoff
- Stage 6.3 (1-step): 0.016m RMSE, 9.32x drift
- Stage 7.1 (K=5): 0.030m RMSE (+87%), 7.57x drift (-19%)
- Stage 7.2 (K=3→5→7): 0.028m RMSE (+75%), 8.05x drift (-14%)

**Pattern**: 1-step accuracy feda edip multi-step stability kazanıyoruz.
**Problem**: Stage 7.2'de 1-step iyileştirdik ama multi-step kötüleşti - yanlış optimization!

## Stage 7.3 Strateji: Direct K=10

### Yaklaşım
**Direct exposure K=10 ile eğitim** - curriculum yok:
```
Single Phase:
  - Rollout steps: 10
  - Epochs: 60
  - Batch size: 32 (memory için küçültüldü)
  - Learning rate: 3e-4 (K=10 için conservative)
  - LR schedule: ReduceLROnPlateau (patience=5, factor=0.5)
```

### Neden Direct?
1. **Curriculum overhead yok**: 3 faz geçiş kaybı ortadan kalkar
2. **Direct K=10 exposure**: Model doğrudan 10-step görecek
3. **Daha uzun K=10 eğitimi**: 60 epoch hep K=10'da (vs curriculum'da 25)
4. **Simplified pipeline**: Tek faz, daha kolay debug

### Hyperparameter Değişiklikleri

| Param | Stage 7.1 (K=5) | Stage 7.2 (K=7) | Stage 7.3 (K=10) | Neden |
|-------|----------------|----------------|------------------|-------|
| Rollout K | 5 | 3→5→7 | **10** | Direct target |
| Epochs | 40 | 60 (15+20+25) | **60** | Yeterli öğrenme |
| Batch Size | 64 | 64→64→48 | **32** | Memory + stability |
| LR | 5e-4 | 4e-4→3e-4→2e-4 | **3e-4** | Conservative start |
| LR Decay | 0.5 @ 5ep | 0.5 @ 5ep | **0.5 @ 5ep** | Aynı |

### Beklenen Sonuçlar

**Best Case** ⭐:
- 10-step drift: **<6x** (hedef başarılı!)
- 1-step RMSE: ~0.032-0.035m (kabul edilebilir tradeoff)
- 30-step drift: ~18-20x (%15+ iyileşme)

**Realistic Case**:
- 10-step drift: **6-7x** (Stage 7.1'den iyileşme)
- 1-step RMSE: ~0.033-0.036m
- 30-step drift: ~20-22x (%5-10 iyileşme)

**Worst Case**:
- 10-step drift: ~8x (Stage 7.2 seviyesi)
- K=10 model için çok zor, diverge ediyor
- → Plan B: K=8 ile deneme veya ensemble

### Risk Değerlendirmesi

**Teknik Riskler**:
1. **Memory**: K=10 büyük rollout buffer → batch 32'ye düşürdük ✓
2. **Training instability**: K=10 gradient büyük → LR 3e-4 conservative ✓
3. **Overfitting**: 60 epoch K=10'da uzun → validation monitoring ✓
4. **Divergence**: Erken epochlarda loss explode → gradient clip 1.0 ekleyeceğiz ✓

**Strateji Riskleri**:
1. **K=10 çok zor**: Model öğrenemiyor → K=8 fallback hazır olmalı
2. **1-step accuracy kaybı**: >0.040m RMSE → unacceptable, rollback
3. **<6x başarılamazsa**: Stage 8'e (ensemble/hybrid architecture) geçiş

### Başarı Kriterleri

**Minimum (Stage 7 Pass)**:
- ✅ 10-step drift <7x (Stage 7.1'den iyileşme)
- ✅ 1-step RMSE <0.040m (kabul edilebilir accuracy)
- ✅ Hybrid: 0 penetrations (guaranteed)
- ✅ Training converges (no divergence)

**Target (Excellent)**:
- 🎯 10-step drift <6x (original goal)
- 🎯 30-step drift <20x
- 🎯 1-step RMSE <0.035m
- 🎯 Energy drift <20% @ 10-step

**Stretch (Perfect)**:
- ⭐ 10-step drift <5x
- ⭐ 60-step drift <30x (long-term stability)
- ⭐ 1-step RMSE <0.032m (minimal tradeoff)

## Implementation Plan

### 7.3.1: Code Modifications
**Files**: `crates/training/src/train_multistep.rs`

1. Add `stage7_direct_k10()` config:
```rust
pub fn stage7_direct_k10() -> MultiStepConfig {
    MultiStepConfig {
        rollout_steps: 10,
        batch_size: 32,
        max_epochs: 60,
        learning_rate: 3e-4,
        lr_scheduler: LRScheduler::ReduceLROnPlateau {
            patience: 5,
            factor: 0.5,
            min_lr: 1e-5,
        },
        gradient_clip: Some(1.0), // NEW: prevent K=10 gradient explosion
        val_rollout_samples: 100,
        checkpoint_every: 5,
    }
}
```

2. Update CLI command:
```rust
// New: train-k10 command (direct K=10)
Commands::TrainK10 { run_dir } => {
    let config = stage7_direct_k10();
    train_multistep(&run_dir, &config)?;
}
```

**Estimated**: 30 minutes

### 7.3.2: Training Execution
**Command**:
```bash
cargo run --release --bin physics-ai-cli -- train-k10 output/runs/stage7-3-k10
```

**Monitoring**:
```bash
# Watch progress
tail -f /tmp/stage7-3-k10.log

# Check every 15 min
grep "Best Val" /tmp/stage7-3-k10.log | tail -5
```

**Expected Duration**: ~6-7 hours (K=10 slower than K=5)

**Early Stop Conditions**:
- Val loss plateau >15 epochs: training saturated
- Val loss >0.050 @ epoch 30: not converging, tune LR
- Train loss explode: reduce LR or batch size

**Estimated**: 6-7 hours runtime + 1 hour monitoring

### 7.3.3: Evaluation
**Commands**:
```bash
# 10-step rollout (pure + hybrid)
cargo run --release --bin physics-ai-cli -- rollout output/runs/stage7-3-k10/best_model.bin 10
cargo run --release --bin physics-ai-cli -- rollout output/runs/stage7-3-k10/best_model.bin 10 --hybrid

# 30-step rollout
cargo run --release --bin physics-ai-cli -- rollout output/runs/stage7-3-k10/best_model.bin 30
cargo run --release --bin physics-ai-cli -- rollout output/runs/stage7-3-k10/best_model.bin 30 --hybrid

# 60-step rollout (stretch goal)
cargo run --release --bin physics-ai-cli -- rollout output/runs/stage7-3-k10/best_model.bin 60 --hybrid
```

**Metrics to Track**:
1. **Drift @ 10-step**: Pure ML + Hybrid
2. **Drift @ 30-step**: Compare with Stage 7.1/7.2
3. **1-step RMSE**: Tradeoff acceptable?
4. **Energy conservation**: Mean |rel drift| @ 10-step
5. **Penetrations**: Hybrid should be 0

**Estimated**: 1.5 hours

### 7.3.4: Results Documentation
**File**: `STAGE_7_3_RESULTS.md`

**Sections**:
1. **Executive Summary**: Did we hit <6x drift?
2. **Training Curves**: Loss progression, LR schedule
3. **Comparison Table**: Stage 7.1 vs 7.2 vs 7.3
4. **Drift Analysis**: 10/30/60-step curves
5. **Energy Conservation**: Improvement metrics
6. **Failure Analysis** (if <6x not achieved): Why + next steps
7. **Stage 7 Completion**: Overall assessment

**Estimated**: 1-2 hours

## Stage 7.3 Timeline

| Task | Duration | Cumulative |
|------|----------|------------|
| 7.3.1 Code | 30 min | 0.5h |
| 7.3.2 Training | 6-7h | 7h |
| 7.3.3 Evaluation | 1.5h | 8.5h |
| 7.3.4 Documentation | 1-2h | 10h |
| **Total** | **~10 hours** | |

**Wall-clock**: ~10-11 hours (training overnight)

## Fallback Plans

### If K=10 Doesn't Converge (<20 epochs)
**Plan B1**: Reduce to K=8
```rust
rollout_steps: 8,
batch_size: 40,
learning_rate: 4e-4,
```
Expected: More stable, 10-step drift ~7-7.5x

### If <6x Drift Not Achieved (but converges)
**Plan B2**: Extended Training
- Continue from best_model.bin
- +30 epochs with LR 1e-4
- May squeeze 5-10% more improvement

**Plan B3**: Move to Stage 8
- Accept 6-7x drift as "good enough"
- Focus on ensemble/hybrid architecture
- Different angle: improve physics integration

### If 1-Step RMSE >0.040m (Unacceptable)
**Plan C**: Hybrid Training Objective
```rust
loss = 0.7 * loss_1step + 0.3 * loss_multistep
```
Balance 1-step accuracy with multi-step stability

## Success Definition

**Stage 7.3 Success** = ANY of:
1. ✅ 10-step drift <6x (target achieved)
2. ✅ 10-step drift <7x + energy drift <15% (strong overall)
3. ✅ 30-step drift <20x (long-term superior)

**Stage 7 Overall Success** = ALL of:
1. ✅ Multi-step training implemented (Stage 7.1)
2. ✅ Curriculum learning explored (Stage 7.2)
3. ✅ Direct K=10 attempted (Stage 7.3)
4. ✅ Drift improvement >15% vs Stage 6 baseline (9.32x)
5. ✅ Documented learnings for future work

**Current Status**: Stage 7.1 achieved 7.57x (19% improvement), Stage 7.3 targeting <6x (36% improvement).

## Next Steps

1. **Immediate**: Implement `stage7_direct_k10()` config
2. **Build & Test**: Verify compilation, dry-run 1 epoch
3. **Launch Training**: Background process, 6-7h
4. **Monitor**: Check progress every 30-60 min
5. **Evaluate**: Full rollout suite @ 10/30/60 steps
6. **Document**: Stage 7.3 results + Stage 7 completion
7. **Decide**: Stage 8 direction based on results

---

**Goal**: Direct K=10 multi-step training to achieve <6x drift @ 10-step rollout.

**Strategy**: Eliminate curriculum overhead, maximize K=10 exposure, conservative hyperparameters.

**Timeline**: ~10 hours total, training overnight.

**Success Threshold**: <7x drift (good), <6x drift (excellent), <5x drift (perfect).
