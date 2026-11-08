# Stage 6: Real Physics Integration - Implementation Plan

**Date:** November 8, 2026  
**Status:** PLANNING  
**Estimated Duration:** 12-16 hours  
**Priority:** HIGH (Core framework validation)

## Objective

Integrate real physics simulations (gravity, collisions, boundaries) with ML predictions to create a hybrid physics-ML system. Validate that our ML pipeline can handle real-world physics scenarios beyond simple free-fall.

## Motivation

**Current State:**
- ✅ ML model trained on simple free-fall (gravity only)
- ✅ Excellent 1-step predictions (0.005m RMSE)
- ✅ Proven data pipeline, training, evaluation
- ❌ No collision detection
- ❌ No boundaries
- ❌ Limited physics complexity

**Target State:**
- ✅ Ground plane collision
- ✅ Box boundaries (container)
- ✅ ML predictions + physics constraints
- ✅ Realistic bounce and damping
- ✅ Validated on complex scenarios

**Why Now:**
- Framework is stable and tested
- Model quality is sufficient (Stage 5)
- Need to validate ML with real physics
- Foundation for production applications

## Substages

### 6.1: Blender Physics Simulation ⏱️ 3-4 hours

**Goal:** Generate training data with ground collision and boundaries.

**Changes to `blender/generate_smoke.py`:**

1. **Add ground plane:**
   ```python
   bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, 0))
   ground = bpy.context.active_object
   ground.name = "Ground"
   ```

2. **Add collision modifier:**
   ```python
   bpy.ops.rigidbody.object_add(type='PASSIVE')
   ground.rigid_body.collision_shape = 'MESH'
   ground.rigid_body.friction = 0.5
   ground.rigid_body.restitution = 0.7  # Bounce
   ```

3. **Add box boundaries (optional):**
   ```python
   # Create invisible collision box
   # -10 to +10 in X, Y
   # 0 to 20 in Z
   ```

4. **Update sphere settings:**
   ```python
   bpy.ops.rigidbody.object_add(type='ACTIVE')
   sphere.rigid_body.collision_shape = 'SPHERE'
   sphere.rigid_body.use_deactivation = False  # Always simulate
   ```

5. **Vary initial conditions:**
   ```python
   # Drop height: 2-10m
   # Horizontal velocity: -2 to +2 m/s
   # Ensure hits ground within 120 frames
   ```

**Expected Output:**
- Bouncing trajectories with energy loss
- Multiple bounces (2-5 per simulation)
- Resting state after bounces
- Friction effects on horizontal motion

**Validation:**
- Verify energy decreases after bounce
- Check restitution coefficient (bounce height ratio)
- Confirm resting state stability

**Deliverables:**
- Modified `generate_smoke.py`
- 100 simulations with ground collision
- JSONL with bounce events
- Visual verification (save .blend file)

---

### 6.2: Schema Extension ⏱️ 1-2 hours

**Goal:** Extend schema to capture collision events and boundary contacts.

**New Fields (optional metadata):**
```rust
// In PhysicsRecord or separate CollisionEvent type
pub struct CollisionMetadata {
    pub is_colliding: bool,
    pub collision_normal: Option<[f64; 3]>,  // Surface normal
    pub contact_point: Option<[f64; 3]>,
    pub collision_impulse: Option<f64>,      // Impulse magnitude
}
```

**Or simpler: Implicit from velocity discontinuity**
- Detect collision from velocity change |Δv| > threshold
- No schema change needed if we infer collisions

**Recommendation:** Start without schema changes. Detect collisions analytically from velocity jumps.

**Validation:**
- Time-series plot showing velocity discontinuities
- Count detected collisions vs expected
- Verify first bounce timing

**Deliverables:**
- Collision detection utility (optional)
- Validation script
- Documentation of collision characteristics

---

### 6.3: Model Adaptation ⏱️ 2-3 hours

**Goal:** Adapt model to handle collision physics.

**Option A: No changes (test generalization)**
- Train on collision data as-is
- See if ResNet learns collision dynamics
- **Pro:** No code changes, tests generalization
- **Con:** May not learn complex discontinuities

**Option B: Add collision indicator feature**
- Detect collision from |Δv_prev| > threshold
- Add as 14th input feature: `is_post_collision`
- **Pro:** Explicit signal helps learning
- **Con:** Requires feature engineering

**Option C: Separate collision model**
- Collision detector → triggers collision physics
- ML predicts smooth motion only
- **Pro:** Clean separation of concerns
- **Con:** More complex architecture

**Recommendation:** Start with Option A, fall back to B if needed.

**Changes:**
- Update `MODEL_INPUT_FEATURES` if adding collision indicator
- Retrain on collision data
- Evaluate separately on bounce vs free-fall segments

**Deliverables:**
- Trained model on collision data
- Evaluation metrics (overall + per-phase)
- Analysis of collision vs free-fall accuracy

---

### 6.4: Hybrid Physics-ML System ⏱️ 4-5 hours

**Goal:** Combine ML predictions with physics constraints.

**Architecture:**
```
Input State (t) 
    ↓
ML Prediction (Δx, Δv)
    ↓
Physics Constraints
    ├─ Ground collision check (z < 0?)
    ├─ Boundary check (|x|, |y| > 10?)
    ├─ Apply collision response (bounce)
    └─ Velocity damping (friction)
    ↓
Corrected State (t+1)
```

**Implementation:**

1. **Collision detector:**
   ```rust
   fn detect_collision(pos: [f64; 3], vel: [f64; 3]) -> Option<CollisionEvent> {
       if pos[2] <= 0.0 && vel[2] < 0.0 {
           Some(CollisionEvent::Ground { ... })
       } else {
           None
       }
   }
   ```

2. **Collision response:**
   ```rust
   fn apply_bounce(
       vel: [f64; 3], 
       normal: [f64; 3], 
       restitution: f64
   ) -> [f64; 3] {
       // Reflect velocity along normal
       // vel' = vel - (1 + e) * (vel · n) * n
       let vn = dot(vel, normal);
       let reflect = scale(normal, (1.0 + restitution) * vn);
       subtract(vel, reflect)
   }
   ```

3. **Hybrid rollout:**
   ```rust
   pub fn hybrid_rollout(
       model: &PhysicsModel,
       initial_state: State,
       num_steps: usize,
       physics_params: PhysicsParams,
   ) -> Vec<State> {
       let mut states = vec![initial_state];
       
       for _ in 0..num_steps {
           let current = states.last().unwrap();
           
           // ML prediction
           let (pred_pos, pred_vel) = model.predict(current);
           
           // Physics constraints
           let (final_pos, final_vel) = apply_physics_constraints(
               pred_pos, 
               pred_vel, 
               &physics_params
           );
           
           states.push(State { pos: final_pos, vel: final_vel, .. });
       }
       
       states
   }
   ```

4. **Physics parameters:**
   ```rust
   pub struct PhysicsParams {
       pub gravity: [f64; 3],
       pub ground_level: f64,
       pub restitution: f64,     // Bounce coefficient
       pub friction: f64,         // Horizontal damping
       pub boundary_box: Option<BoundingBox>,
   }
   ```

**Evaluation:**
- Pure ML rollout vs Hybrid rollout
- Measure penetration violations (z < 0)
- Energy conservation (should decrease)
- Qualitative trajectory visualization

**Deliverables:**
- `hybrid_rollout()` function
- Physics constraint module
- Comparison metrics (ML-only vs Hybrid)
- Visualization of corrected trajectories

---

### 6.5: Evaluation & Validation ⏱️ 2-3 hours

**Goal:** Comprehensive evaluation of hybrid system.

**Metrics:**

1. **Prediction accuracy:**
   - 1-step RMSE (collision vs free-fall)
   - 10-step RMSE
   - Drift factor

2. **Physics compliance:**
   - Ground penetration violations (count, max depth)
   - Energy conservation (total energy over time)
   - Bounce height ratio (measured vs theoretical)
   - Resting state stability

3. **Hybrid effectiveness:**
   - Pure ML penetrations
   - Hybrid penetrations (should be 0)
   - Energy drift (ML vs Hybrid)

**Test Scenarios:**

1. **Single bounce:**
   - Drop from 5m
   - One bounce, then rest
   - Verify restitution

2. **Multiple bounces:**
   - Drop from 10m
   - 3-5 bounces
   - Verify energy decay

3. **Angled impact:**
   - Horizontal velocity + gravity
   - Bounce with direction change
   - Verify friction effects

4. **Boundary test:**
   - Lateral motion
   - Box boundary collision
   - Verify reflection

**Deliverables:**
- Evaluation report with all metrics
- Plots: trajectories, energy, violations
- Test case results (pass/fail)
- Recommendations for improvements

---

## Success Criteria

### Must Have ✅
- [ ] Generate 100 simulations with ground collision
- [ ] Train model on collision data
- [ ] Implement hybrid rollout with collision detection
- [ ] Zero ground penetration in hybrid rollout
- [ ] Energy decreases correctly in hybrid rollout
- [ ] Documentation of architecture and results

### Should Have 🎯
- [ ] 1-step RMSE <0.01m on collision data
- [ ] 10-step drift <15x (relaxed from free-fall due to complexity)
- [ ] Bounce height prediction within 20% of actual
- [ ] Resting state correctly identified (v ≈ 0)

### Nice to Have 🌟
- [ ] Boundary box collision support
- [ ] Multiple object simulation
- [ ] Real-time visualization tool
- [ ] Comparison with pure physics simulation

## Technical Risks

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| ML can't learn collision dynamics | Medium | High | Fall back to Option B (collision feature) |
| Ground penetration in ML rollout | High | Medium | Expected, fixed by hybrid system |
| Restitution varies unpredictably | Low | Low | Use fixed coefficient in training |
| Boundary collision too complex | Medium | Medium | Start with ground only, add boundaries later |
| Energy not conserved in hybrid | Medium | Medium | Add energy correction term |

## Dependencies

**External:**
- None (all internal tools)

**Internal:**
- Stage 5 model architecture (ResNet)
- Existing data pipeline (prepare, train, evaluate)
- Rollout evaluation infrastructure

**Blocking:**
- None

## Timeline

| Substage | Duration | Start | End |
|----------|----------|-------|-----|
| 6.1 Blender Physics | 3-4h | Day 1 | Day 1 |
| 6.2 Schema Extension | 1-2h | Day 1 | Day 1 |
| 6.3 Model Adaptation | 2-3h | Day 2 | Day 2 |
| 6.4 Hybrid System | 4-5h | Day 2-3 | Day 3 |
| 6.5 Evaluation | 2-3h | Day 3 | Day 3 |
| **Total** | **12-16h** | - | **3 days** |

## Deliverables

**Code:**
- Modified `blender/generate_smoke.py`
- New `crates/physics/` (optional, or add to training)
- `hybrid_rollout.rs`
- Collision detection utilities
- Updated tests

**Data:**
- 100 collision simulations (JSONL)
- Trained model on collision data
- Evaluation metrics (CSV)

**Documentation:**
- Stage 6 completion report
- Hybrid system architecture (ADR-0006)
- User guide for hybrid rollout
- Collision physics reference

**Experiments:**
- `output/runs/stage6-collision-100/`
- Comparison plots (ML vs Hybrid)
- Test case results

## Next Steps After Stage 6

**If Successful:**
- Stage 7: Visualization & UI
  - Real-time trajectory viewer
  - Interactive parameter tuning
  - Blender addon integration

**If Challenges:**
- Revisit Stage 5.4 (mini-batch multi-step training)
- Physics-informed loss (energy conservation)
- Investigate why collision learning is hard

## Open Questions

1. **Should we add collision metadata to schema?**
   - Pro: Explicit information for debugging
   - Con: Schema version bump, migration
   - **Decision:** Start without, add if needed

2. **How to handle multi-object collisions?**
   - Not in scope for Stage 6
   - Future: Stage 8 (Extensions)

3. **Energy correction in hybrid system?**
   - Monitor energy drift
   - Add correction if drift >10%

4. **Boundary box or just ground?**
   - Start with ground only
   - Add boundaries if time permits

## References

- Blender Rigid Body Physics: https://docs.blender.org/manual/en/latest/physics/rigid_body/
- Collision Response: https://www.cs.cmu.edu/~baraff/papers/sig95.pdf
- Physics-based Animation: https://www.cs.ubc.ca/~rbridson/fluidsimulation/

---

**Status:** READY TO START  
**Priority:** HIGH  
**Prepared by:** Kenan AY  
**Date:** November 8, 2026
