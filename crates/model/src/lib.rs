//! # Model: Physics Prediction Networks
//!
//! Two architectures available:
//! 1. **PhysicsMLP**: Simple 13→64→64→6 network (5,446 params)
//! 2. **PhysicsResNet**: ResNet-style with skip connections (35,974 params)
//!
//! ## PhysicsResNet Architecture
//! ```text
//! Input (13) → Dense(128) → ReLU
//!              ↓
//!         ResBlock(128) → Dense(128) → ReLU → Dense(128) → ReLU
//!              ↓    ↑
//!              └────┘ (skip connection)
//!              ↓
//!         ResBlock(128) → Dense(128) → ReLU → Dense(128) → ReLU
//!              ↓    ↑
//!              └────┘ (skip connection)
//!              ↓
//!         Dense(64) → ReLU
//!              ↓
//!         Dense(6 deltas)
//! ```

use burn::{
    module::Module,
    nn::{Linear, LinearConfig, Relu},
    tensor::{activation, Device, Tensor},
};

/// Physics prediction MLP: 13 → 64 → 64 → 6
///
/// Predicts residual deltas from current state:
/// - Input: [pos_xyz, vel_xyz, grav_xyz, mass, friction, restitution, dt] (13)
/// - Output: [delta_pos_xyz, delta_vel_xyz] (6)
#[derive(Module, Debug)]
pub struct PhysicsMLP {
    fc1: Linear,
    fc2: Linear,
    fc3: Linear,
    activation: Relu,
}

impl PhysicsMLP {
    /// Create a new PhysicsMLP with the standard architecture.
    ///
    /// # Architecture
    /// - Input: 13 features
    /// - Hidden 1: 64 neurons + ReLU
    /// - Hidden 2: 64 neurons + ReLU
    /// - Output: 6 deltas
    pub fn new(device: &Device) -> Self {
        let fc1 = LinearConfig::new(13, 64).init(device);
        let fc2 = LinearConfig::new(64, 64).init(device);
        let fc3 = LinearConfig::new(64, 6).init(device);
        let activation = Relu::new();

        Self {
            fc1,
            fc2,
            fc3,
            activation,
        }
    }

    /// Forward pass: input [batch, 13] -> output [batch, 6]
    ///
    /// # Arguments
    /// - `x`: Input tensor [batch_size, 13]
    ///
    /// # Returns
    /// - Output tensor [batch_size, 6] with predicted deltas
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let x = self.fc1.forward(x);
        let x = self.activation.forward(x);
        let x = self.fc2.forward(x);
        let x = self.activation.forward(x);
        self.fc3.forward(x)
    }

    /// Get number of parameters in the model
    pub fn num_params() -> usize {
        (13 * 64 + 64) + (64 * 64 + 64) + (64 * 6 + 6)
    }
}

/// Residual Block with skip connection
///
/// # Architecture
/// ```text
/// input → Linear(hidden) → ReLU → Linear(hidden) → ReLU → output
///   ↓                                                        ↑
///   └────────────────────────────────────────────────────────┘
///                        (skip connection)
/// ```
#[derive(Module, Debug)]
pub struct ResBlock {
    fc1: Linear,
    fc2: Linear,
    activation: Relu,
}

impl ResBlock {
    /// Create a new residual block
    ///
    /// # Arguments
    /// - `hidden_size`: Number of neurons (both input and output)
    /// - `device`: Device to initialize the block on
    pub fn new(hidden_size: usize, device: &Device) -> Self {
        let fc1 = LinearConfig::new(hidden_size, hidden_size).init(device);
        let fc2 = LinearConfig::new(hidden_size, hidden_size).init(device);
        let activation = Relu::new();

        Self {
            fc1,
            fc2,
            activation,
        }
    }

    /// Forward pass with skip connection
    ///
    /// # Arguments
    /// - `x`: Input tensor [batch_size, hidden_size]
    ///
    /// # Returns
    /// - Output tensor [batch_size, hidden_size] with residual added
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let residual = x.clone();
        let x = self.fc1.forward(x);
        let x = self.activation.forward(x);
        let x = self.fc2.forward(x);
        let x = self.activation.forward(x);
        x + residual // Skip connection
    }
}

/// Physics prediction ResNet: 13 → 128 → ResBlock(128) × 2 → 64 → 6
///
/// ResNet-style architecture with skip connections for better gradient flow
/// and stability in multi-step rollouts.
///
/// # Architecture
/// - Input: 13 features
/// - Hidden 1: 128 neurons + ReLU
/// - ResBlock 1: 128 → 128 → 128 (with skip)
/// - ResBlock 2: 128 → 128 → 128 (with skip)
/// - Hidden 2: 64 neurons + ReLU
/// - Output: 6 deltas
///
/// # Parameters
/// - Layer 1: (13 × 128) + 128 = 1,792
/// - ResBlock1 fc1: (128 × 128) + 128 = 16,512
/// - ResBlock1 fc2: (128 × 128) + 128 = 16,512
/// - ResBlock2 fc1: (128 × 128) + 128 = 16,512
/// - ResBlock2 fc2: (128 × 128) + 128 = 16,512
/// - Layer 2: (128 × 64) + 64 = 8,256
/// - Output: (64 × 6) + 6 = 390
/// - **Total: 76,486 parameters**
#[derive(Module, Debug)]
pub struct PhysicsResNet {
    fc1: Linear,
    res_block1: ResBlock,
    res_block2: ResBlock,
    fc2: Linear,
    fc_out: Linear,
    activation: Relu,
}

impl PhysicsResNet {
    /// Create a new PhysicsResNet with ResNet-style architecture
    pub fn new(device: &Device) -> Self {
        let fc1 = LinearConfig::new(13, 128).init(device);
        let res_block1 = ResBlock::new(128, device);
        let res_block2 = ResBlock::new(128, device);
        let fc2 = LinearConfig::new(128, 64).init(device);
        let fc_out = LinearConfig::new(64, 6).init(device);
        let activation = Relu::new();

        Self {
            fc1,
            res_block1,
            res_block2,
            fc2,
            fc_out,
            activation,
        }
    }

    /// Forward pass: input [batch, 13] -> output [batch, 6]
    ///
    /// # Arguments
    /// - `x`: Input tensor [batch_size, 13]
    ///
    /// # Returns
    /// - Output tensor [batch_size, 6] with predicted deltas
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let x = self.fc1.forward(x);
        let x = self.activation.forward(x);
        let x = self.res_block1.forward(x);
        let x = self.res_block2.forward(x);
        let x = self.fc2.forward(x);
        let x = self.activation.forward(x);
        self.fc_out.forward(x)
    }

    /// Get number of parameters in the model
    pub fn num_params() -> usize {
        // fc1: 13 × 128 + 128
        let fc1_params = 13 * 128 + 128;
        // res_block1: (128×128 + 128) × 2 layers
        let res1_params = (128 * 128 + 128) * 2;
        // res_block2: (128×128 + 128) × 2 layers
        let res2_params = (128 * 128 + 128) * 2;
        // fc2: 128 × 64 + 64
        let fc2_params = 128 * 64 + 64;
        // fc_out: 64 × 6 + 6
        let out_params = 64 * 6 + 6;

        fc1_params + res1_params + res2_params + fc2_params + out_params
    }
}

/// Gated Recurrent Unit (GRU) cell for temporal physics state evolution.
#[derive(Module, Debug)]
pub struct PhysicsGRUCell {
    w_z: Linear,
    u_z: Linear,
    w_r: Linear,
    u_r: Linear,
    w_h: Linear,
    u_h: Linear,
}

impl PhysicsGRUCell {
    pub fn new(input_size: usize, hidden_size: usize, device: &Device) -> Self {
        Self {
            w_z: LinearConfig::new(input_size, hidden_size).init(device),
            u_z: LinearConfig::new(hidden_size, hidden_size).init(device),
            w_r: LinearConfig::new(input_size, hidden_size).init(device),
            u_r: LinearConfig::new(hidden_size, hidden_size).init(device),
            w_h: LinearConfig::new(input_size, hidden_size).init(device),
            u_h: LinearConfig::new(hidden_size, hidden_size).init(device),
        }
    }

    /// Update hidden state `h` [batch, hidden] given input `x` [batch, input].
    pub fn step(&self, x: Tensor<2>, h: Tensor<2>) -> Tensor<2> {
        let z = activation::sigmoid(self.w_z.forward(x.clone()) + self.u_z.forward(h.clone()));
        let r = activation::sigmoid(self.w_r.forward(x.clone()) + self.u_r.forward(h.clone()));
        let h_tilde = activation::tanh(self.w_h.forward(x) + self.u_h.forward(r * h.clone()));
        (Tensor::ones_like(&z) - z.clone()) * h + z * h_tilde
    }
}

/// Stage 9 Temporal Physics Network (GRU + Residual Decoder).
///
/// Processes either a temporal sequence `[batch, seq_len, 13]` via `forward_sequence`
/// or a single state `[batch, 13]` via `forward`, predicting `[batch, 6]` deltas.
#[derive(Module, Debug)]
pub struct PhysicsTemporalNet {
    gru: PhysicsGRUCell,
    res_block: ResBlock,
    fc_mid: Linear,
    fc_out: Linear,
    activation: Relu,
}

impl PhysicsTemporalNet {
    pub const HIDDEN_SIZE: usize = 128;

    pub fn new(device: &Device) -> Self {
        Self {
            gru: PhysicsGRUCell::new(13, Self::HIDDEN_SIZE, device),
            res_block: ResBlock::new(Self::HIDDEN_SIZE, device),
            fc_mid: LinearConfig::new(Self::HIDDEN_SIZE, 64).init(device),
            fc_out: LinearConfig::new(64, 6).init(device),
            activation: Relu::new(),
        }
    }

    /// Forward pass over a sequence of states: `[batch, seq_len, 13] -> [batch, 6]`.
    pub fn forward_sequence(&self, seq: Tensor<3>) -> Tensor<2> {
        let [batch_size, seq_len, feat_dim] = seq.shape().dims::<3>();
        let device = seq.device();
        let mut h = Tensor::<2>::zeros([batch_size, Self::HIDDEN_SIZE], &device);

        for t in 0..seq_len {
            let x_t = seq
                .clone()
                .slice([0..batch_size, t..t + 1, 0..feat_dim])
                .reshape([batch_size, feat_dim]);
            h = self.gru.step(x_t, h);
        }

        let h = self.res_block.forward(h);
        let h = self.activation.forward(self.fc_mid.forward(h));
        self.fc_out.forward(h)
    }

    /// Single-step forward pass: `[batch, 13] -> [batch, 6]`.
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let [batch_size, feat_dim] = x.shape().dims::<2>();
        self.forward_sequence(x.reshape([batch_size, 1, feat_dim]))
    }
}

/// Stage 10 Inverse Physics Network (GRU Trajectory Encoder -> Parameter Regressor).
///
/// Observes ONLY trajectory kinematics `[batch, seq_len, 6]` (`pos_xyz, vel_xyz`)
/// without peeking at physical constants, and predicts `[batch, 3]`:
/// `[restitution, friction, gravity_mag]`.
#[derive(Module, Debug)]
pub struct InversePhysicsNet {
    gru: PhysicsGRUCell,
    res_block: ResBlock,
    fc_mid: Linear,
    fc_out: Linear,
    activation: Relu,
}

impl InversePhysicsNet {
    pub const INPUT_DIM: usize = 6;
    pub const HIDDEN_SIZE: usize = 64;
    pub const OUTPUT_DIM: usize = 3;

    pub fn new(device: &Device) -> Self {
        Self {
            gru: PhysicsGRUCell::new(Self::INPUT_DIM, Self::HIDDEN_SIZE, device),
            res_block: ResBlock::new(Self::HIDDEN_SIZE, device),
            fc_mid: LinearConfig::new(Self::HIDDEN_SIZE, 32).init(device),
            fc_out: LinearConfig::new(32, Self::OUTPUT_DIM).init(device),
            activation: Relu::new(),
        }
    }

    /// Forward pass over an observed kinematic trajectory:
    /// `[batch, seq_len, 6] -> [batch, 3]` (`[restitution, friction, gravity_mag]`).
    pub fn forward_sequence(&self, seq: Tensor<3>) -> Tensor<2> {
        let [batch_size, seq_len, feat_dim] = seq.shape().dims::<3>();
        let device = seq.device();
        let mut h = Tensor::<2>::zeros([batch_size, Self::HIDDEN_SIZE], &device);

        for t in 0..seq_len {
            let x_t = seq
                .clone()
                .slice([0..batch_size, t..t + 1, 0..feat_dim])
                .reshape([batch_size, feat_dim]);
            h = self.gru.step(x_t, h);
        }

        let h = self.res_block.forward(h);
        let h = self.activation.forward(self.fc_mid.forward(h));
        self.fc_out.forward(h)
    }
}

/// Stage 11 Armature Secondary Motion Network (GRU Sequence -> Spring-Bone Angles).
///
/// Consumes `[batch, seq_len, 9]` (`root_pos[3], root_vel[3], root_yaw, stiffness, damping`)
/// and predicts `[batch, 4]` (`mid_pitch, mid_roll, tip_pitch, tip_roll` in radians).
#[derive(Module, Debug)]
pub struct SecondaryMotionNet {
    gru: PhysicsGRUCell,
    res_block: ResBlock,
    fc_mid: Linear,
    fc_out: Linear,
    activation: Relu,
}

impl SecondaryMotionNet {
    pub const INPUT_DIM: usize = 9;
    pub const HIDDEN_SIZE: usize = 64;
    pub const OUTPUT_DIM: usize = 4;

    pub fn new(device: &Device) -> Self {
        Self {
            gru: PhysicsGRUCell::new(Self::INPUT_DIM, Self::HIDDEN_SIZE, device),
            res_block: ResBlock::new(Self::HIDDEN_SIZE, device),
            fc_mid: LinearConfig::new(Self::HIDDEN_SIZE, 32).init(device),
            fc_out: LinearConfig::new(32, Self::OUTPUT_DIM).init(device),
            activation: Relu::new(),
        }
    }

    pub fn forward_sequence(&self, seq: Tensor<3>) -> Tensor<2> {
        let [batch_size, seq_len, feat_dim] = seq.shape().dims::<3>();
        let device = seq.device();
        let mut h = Tensor::<2>::zeros([batch_size, Self::HIDDEN_SIZE], &device);

        for t in 0..seq_len {
            let x_t = seq
                .clone()
                .slice([0..batch_size, t..t + 1, 0..feat_dim])
                .reshape([batch_size, feat_dim]);
            h = self.gru.step(x_t, h);
        }

        let h = self.res_block.forward(h);
        let h = self.activation.forward(self.fc_mid.forward(h));
        self.fc_out.forward(h)
    }
}

/// Stage 12 Multi-Body 6-DoF Graph Neural Network (Message-Passing GNN).
///
/// Processes `N` interacting rigid bodies, each with 13-D 6-DoF state:
/// `[pos(3), vel(3), quat(4), ang_vel(3)]`.
/// Computes pairwise directed interaction messages using `[h_i, h_j, rel_pos(3), dist(1), rel_vel(3)]`
/// and predicts per-body 6-DoF residual deltas `[batch, N, 13]`.
#[derive(Module, Debug)]
pub struct MultiBodyGNN {
    node_enc: Linear,
    edge_fc1: Linear,
    edge_fc2: Linear,
    node_upd: Linear,
    res_block: ResBlock,
    decoder: Linear,
    activation: Relu,
}

impl MultiBodyGNN {
    pub const STATE_DIM: usize = 13;
    pub const EDGE_DIM: usize = 7;
    pub const HIDDEN_SIZE: usize = 64;

    pub fn new(device: &Device) -> Self {
        Self {
            node_enc: LinearConfig::new(Self::STATE_DIM, Self::HIDDEN_SIZE).init(device),
            edge_fc1: LinearConfig::new(Self::HIDDEN_SIZE * 2 + Self::EDGE_DIM, Self::HIDDEN_SIZE)
                .init(device),
            edge_fc2: LinearConfig::new(Self::HIDDEN_SIZE, Self::HIDDEN_SIZE).init(device),
            node_upd: LinearConfig::new(Self::HIDDEN_SIZE * 2, Self::HIDDEN_SIZE).init(device),
            res_block: ResBlock::new(Self::HIDDEN_SIZE, device),
            decoder: LinearConfig::new(Self::HIDDEN_SIZE, Self::STATE_DIM).init(device),
            activation: Relu::new(),
        }
    }

    /// Forward pass over `N` interacting bodies: `[batch, N, 13] -> [batch, N, 13]` deltas.
    pub fn forward(&self, states: Tensor<3>) -> Tensor<3> {
        let [batch_size, num_bodies, feat_dim] = states.shape().dims::<3>();
        let device = states.device();

        // Encode every body independently
        let mut h_nodes = Vec::with_capacity(num_bodies);
        let mut pos_nodes = Vec::with_capacity(num_bodies);
        let mut vel_nodes = Vec::with_capacity(num_bodies);

        for i in 0..num_bodies {
            let s_i = states
                .clone()
                .slice([0..batch_size, i..i + 1, 0..feat_dim])
                .reshape([batch_size, feat_dim]);
            pos_nodes.push(s_i.clone().slice([0..batch_size, 0..3]));
            vel_nodes.push(s_i.clone().slice([0..batch_size, 3..6]));
            h_nodes.push(self.activation.forward(self.node_enc.forward(s_i)));
        }

        // Pairwise message passing for all j != i
        let mut out_deltas = Vec::with_capacity(num_bodies);
        for i in 0..num_bodies {
            let mut agg = Tensor::<2>::zeros([batch_size, Self::HIDDEN_SIZE], &device);
            for j in 0..num_bodies {
                if i == j {
                    continue;
                }
                let rel_pos = pos_nodes[j].clone() - pos_nodes[i].clone();
                let dist = (rel_pos.clone().powf_scalar(2.0).sum_dim(1) + 1e-6).sqrt();
                let rel_vel = vel_nodes[j].clone() - vel_nodes[i].clone();
                let edge_in = Tensor::cat(
                    vec![
                        h_nodes[i].clone(),
                        h_nodes[j].clone(),
                        rel_pos,
                        dist,
                        rel_vel,
                    ],
                    1,
                );
                let msg = self.activation.forward(self.edge_fc1.forward(edge_in));
                let msg = self.activation.forward(self.edge_fc2.forward(msg));
                agg = agg + msg;
            }
            let upd_in = Tensor::cat(vec![h_nodes[i].clone(), agg], 1);
            let h_next = self.activation.forward(self.node_upd.forward(upd_in));
            let h_next = self.res_block.forward(h_next);
            out_deltas.push(self.decoder.forward(h_next));
        }

        Tensor::stack::<3>(out_deltas, 1)
    }
}

/// Stage 13 Cloth MeshGraphNets (Deformable Mesh GNN).
///
/// Processes a deformable mesh with `V` vertices, each carrying 10 features:
/// `[pos(3), vel(3), is_pinned(1), wind(3)]`, passing bidirectional messages
/// along structural mesh edges `[u, v]` to predict per-vertex `[Δpos(3), Δvel(3)]`.
#[derive(Module, Debug)]
pub struct ClothMeshGNN {
    node_enc: Linear,
    edge_fc1: Linear,
    edge_fc2: Linear,
    node_upd: Linear,
    res_block: ResBlock,
    decoder: Linear,
    activation: Relu,
}

impl ClothMeshGNN {
    pub const NODE_DIM: usize = 10;
    pub const EDGE_DIM: usize = 4;
    pub const OUT_DIM: usize = 6;
    pub const HIDDEN_SIZE: usize = 48;

    pub fn new(device: &Device) -> Self {
        Self {
            node_enc: LinearConfig::new(Self::NODE_DIM, Self::HIDDEN_SIZE).init(device),
            edge_fc1: LinearConfig::new(Self::HIDDEN_SIZE * 2 + Self::EDGE_DIM, Self::HIDDEN_SIZE)
                .init(device),
            edge_fc2: LinearConfig::new(Self::HIDDEN_SIZE, Self::HIDDEN_SIZE).init(device),
            node_upd: LinearConfig::new(Self::HIDDEN_SIZE * 2, Self::HIDDEN_SIZE).init(device),
            res_block: ResBlock::new(Self::HIDDEN_SIZE, device),
            decoder: LinearConfig::new(Self::HIDDEN_SIZE, Self::OUT_DIM).init(device),
            activation: Relu::new(),
        }
    }

    /// Forward pass over mesh vertices `[batch, V, 10]` with undirected mesh `edges: &[[usize; 2]]`.
    pub fn forward(&self, node_feats: Tensor<3>, edges: &[[usize; 2]]) -> Tensor<3> {
        let [batch_size, num_verts, feat_dim] = node_feats.shape().dims::<3>();
        let device = node_feats.device();

        let mut h_nodes = Vec::with_capacity(num_verts);
        let mut pos_nodes = Vec::with_capacity(num_verts);
        let mut agg: Vec<Tensor<2>> = (0..num_verts)
            .map(|_| Tensor::<2>::zeros([batch_size, Self::HIDDEN_SIZE], &device))
            .collect();

        for v in 0..num_verts {
            let x_v = node_feats
                .clone()
                .slice([0..batch_size, v..v + 1, 0..feat_dim])
                .reshape([batch_size, feat_dim]);
            pos_nodes.push(x_v.clone().slice([0..batch_size, 0..3]));
            h_nodes.push(self.activation.forward(self.node_enc.forward(x_v)));
        }

        // Bidirectional message passing along structural mesh edges
        for &[u, v] in edges {
            for (src, dst) in [(u, v), (v, u)] {
                let rel_pos = pos_nodes[src].clone() - pos_nodes[dst].clone();
                let dist = (rel_pos.clone().powf_scalar(2.0).sum_dim(1) + 1e-6).sqrt();
                let edge_in = Tensor::cat(
                    vec![h_nodes[dst].clone(), h_nodes[src].clone(), rel_pos, dist],
                    1,
                );
                let msg = self.activation.forward(self.edge_fc1.forward(edge_in));
                let msg = self.activation.forward(self.edge_fc2.forward(msg));
                agg[dst] = agg[dst].clone() + msg;
            }
        }

        let mut outputs = Vec::with_capacity(num_verts);
        for v in 0..num_verts {
            let upd = Tensor::cat(vec![h_nodes[v].clone(), agg[v].clone()], 1);
            let h_next = self.activation.forward(self.node_upd.forward(upd));
            let h_next = self.res_block.forward(h_next);
            outputs.push(self.decoder.forward(h_next));
        }

        Tensor::stack::<3>(outputs, 1)
    }
}

/// Stage 14 Fluid Particle GNN (GNS-style Neighborhood Message-Passing Network).
///
/// Processes `P` fluid particles `[batch, P, 10]` (`pos(3), vel(3), wall_dists(3), viscosity(1)`),
/// aggregates pairwise fluid interaction messages weighted by a smooth spatial radial kernel
/// `w(d) = ReLU(1 - d / R)` (differentiable soft cutoff radius `R = 0.55m`),
/// and predicts per-particle `[Δpos(3), Δvel(3)]`.
#[derive(Module, Debug)]
pub struct FluidParticleGNN {
    node_enc: Linear,
    edge_fc1: Linear,
    edge_fc2: Linear,
    node_upd: Linear,
    res_block: ResBlock,
    decoder: Linear,
    activation: Relu,
}

impl FluidParticleGNN {
    pub const NODE_DIM: usize = 10;
    pub const EDGE_DIM: usize = 7;
    pub const OUT_DIM: usize = 6;
    pub const HIDDEN_SIZE: usize = 48;
    pub const INTERACTION_RADIUS: f32 = 0.55;

    pub fn new(device: &Device) -> Self {
        Self {
            node_enc: LinearConfig::new(Self::NODE_DIM, Self::HIDDEN_SIZE).init(device),
            edge_fc1: LinearConfig::new(Self::HIDDEN_SIZE * 2 + Self::EDGE_DIM, Self::HIDDEN_SIZE)
                .init(device),
            edge_fc2: LinearConfig::new(Self::HIDDEN_SIZE, Self::HIDDEN_SIZE).init(device),
            node_upd: LinearConfig::new(Self::HIDDEN_SIZE * 2, Self::HIDDEN_SIZE).init(device),
            res_block: ResBlock::new(Self::HIDDEN_SIZE, device),
            decoder: LinearConfig::new(Self::HIDDEN_SIZE, Self::OUT_DIM).init(device),
            activation: Relu::new(),
        }
    }

    /// Vectorized all-pairs soft-radius message passing over `[batch, P, 10] -> [batch, P, 6]`.
    pub fn forward(&self, particle_feats: Tensor<3>) -> Tensor<3> {
        let [batch_size, num_p, feat_dim] = particle_feats.shape().dims::<3>();
        let device = particle_feats.device();

        let flat_in = particle_feats.clone().reshape([batch_size * num_p, feat_dim]);
        let h_flat = self.activation.forward(self.node_enc.forward(flat_in));
        let h = h_flat.reshape([batch_size, num_p, Self::HIDDEN_SIZE]);

        let pos = particle_feats.clone().slice([0..batch_size, 0..num_p, 0..3]);
        let vel = particle_feats.slice([0..batch_size, 0..num_p, 3..6]);

        // Broadcast pairwise tensors [B, P, P, D]
        let pos_i = pos.clone().reshape([batch_size, num_p, 1, 3]).repeat_dim(2, num_p);
        let pos_j = pos.reshape([batch_size, 1, num_p, 3]).repeat_dim(1, num_p);
        let rel_pos = pos_j - pos_i;
        let dist = (rel_pos.clone().powf_scalar(2.0).sum_dim(3) + 1e-6).sqrt();

        // Smooth spatial kernel weight: w = ReLU(1 - dist / R), zeroing self-loops via (dist > 1e-3)
        let r = Self::INTERACTION_RADIUS as f64;
        let kernel = activation::relu(Tensor::ones_like(&dist) - dist.clone() / r);
        let self_mask = Tensor::<4>::ones([batch_size, num_p, num_p, 1], &device)
            - Tensor::<2>::eye(num_p, &device)
                .reshape([1, num_p, num_p, 1])
                .repeat_dim(0, batch_size);
        let edge_weight = kernel * self_mask;

        let vel_i = vel.clone().reshape([batch_size, num_p, 1, 3]).repeat_dim(2, num_p);
        let vel_j = vel.reshape([batch_size, 1, num_p, 3]).repeat_dim(1, num_p);
        let rel_vel = vel_j - vel_i;

        let h_i = h
            .clone()
            .reshape([batch_size, num_p, 1, Self::HIDDEN_SIZE])
            .repeat_dim(2, num_p);
        let h_j = h
            .clone()
            .reshape([batch_size, 1, num_p, Self::HIDDEN_SIZE])
            .repeat_dim(1, num_p);

        let edge_in = Tensor::cat(vec![h_i, h_j, rel_pos, dist, rel_vel], 3)
            .reshape([batch_size * num_p * num_p, Self::HIDDEN_SIZE * 2 + Self::EDGE_DIM]);
        let msg = self.activation.forward(self.edge_fc1.forward(edge_in));
        let msg = self
            .activation
            .forward(self.edge_fc2.forward(msg))
            .reshape([batch_size, num_p, num_p, Self::HIDDEN_SIZE]);

        let weighted_msg = msg * edge_weight;
        let agg = weighted_msg
            .sum_dim(2)
            .reshape([batch_size * num_p, Self::HIDDEN_SIZE]);

        let h_flat2 = h.reshape([batch_size * num_p, Self::HIDDEN_SIZE]);
        let upd = Tensor::cat(vec![h_flat2, agg], 1);
        let h_next = self.activation.forward(self.node_upd.forward(upd));
        let h_next = self.res_block.forward(h_next);
        self.decoder
            .forward(h_next)
            .reshape([batch_size, num_p, Self::OUT_DIM])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_creation() {
        let device = Device::default();
        let _model = PhysicsMLP::new(&device);

        // Basic smoke test: model should be created successfully
        assert_eq!(PhysicsMLP::num_params(), 5446);
    }

    #[test]
    fn test_resnet_creation() {
        let device = Device::default();
        let _model = PhysicsResNet::new(&device);

        // ResNet should have ~76K parameters
        assert_eq!(PhysicsResNet::num_params(), 76486);
    }

    #[test]
    fn test_forward_pass_shape() {
        let device = Device::default();
        let model = PhysicsMLP::new(&device);

        // Create dummy input: [batch_size=4, features=13]
        let input = Tensor::<2>::zeros([4, 13], &device);

        // Forward pass
        let output = model.forward(input);

        // Check output shape: [batch_size=4, targets=6]
        let shape = output.shape();
        let dims = shape.dims::<2>();
        assert_eq!(dims[0], 4, "Batch size should be preserved");
        assert_eq!(dims[1], 6, "Output should have 6 features");
    }

    #[test]
    fn test_resnet_forward_pass_shape() {
        let device = Device::default();
        let model = PhysicsResNet::new(&device);

        // Create dummy input: [batch_size=4, features=13]
        let input = Tensor::<2>::zeros([4, 13], &device);

        // Forward pass
        let output = model.forward(input);

        // Check output shape: [batch_size=4, targets=6]
        let shape = output.shape();
        let dims = shape.dims::<2>();
        assert_eq!(dims[0], 4, "Batch size should be preserved");
        assert_eq!(dims[1], 6, "Output should have 6 features");
    }

    #[test]
    fn test_forward_pass_deterministic() {
        let device = Device::default();
        let model = PhysicsMLP::new(&device);

        // Same input should produce same output (deterministic)
        let input = Tensor::<2>::ones([2, 13], &device);

        let output1 = model.forward(input.clone());
        let output2 = model.forward(input);

        // Outputs should be identical
        let diff = output1.clone() - output2.clone();
        let max_diff: f32 = diff.abs().max().try_into_scalar().unwrap();

        assert!(
            max_diff < 1e-6,
            "Forward pass should be deterministic, got max_diff={}",
            max_diff
        );
    }

    #[test]
    fn test_output_range() {
        let device = Device::default();
        let model = PhysicsMLP::new(&device);

        // Random-like input
        let input = Tensor::<2>::ones([8, 13], &device) * 0.5;
        let output = model.forward(input);

        // Output should be finite (no NaN or Inf)
        let data = output.try_into_data().unwrap();
        for value in data.try_to_vec::<f32>().unwrap() {
            assert!(value.is_finite(), "Output contains non-finite values");
        }
    }

    #[test]
    fn test_resnet_output_range() {
        let device = Device::default();
        let model = PhysicsResNet::new(&device);

        // Random-like input
        let input = Tensor::<2>::ones([8, 13], &device) * 0.5;
        let output = model.forward(input);

        // Output should be finite (no NaN or Inf)
        let data = output.try_into_data().unwrap();
        for value in data.try_to_vec::<f32>().unwrap() {
            assert!(value.is_finite(), "Output contains non-finite values");
        }
    }

    #[test]
    fn test_temporal_net_single_and_sequence_forward() {
        let device = Device::default();
        let model = PhysicsTemporalNet::new(&device);

        let single = Tensor::<2>::ones([3, 13], &device) * 0.25;
        let out_single = model.forward(single);
        assert_eq!(out_single.shape().dims::<2>(), [3, 6]);

        let seq = Tensor::<3>::ones([3, 5, 13], &device) * 0.25;
        let out_seq = model.forward_sequence(seq);
        assert_eq!(out_seq.shape().dims::<2>(), [3, 6]);
        for v in out_seq.try_into_data().unwrap().try_to_vec::<f32>().unwrap() {
            assert!(v.is_finite(), "Temporal output contains non-finite values");
        }
    }

    #[test]
    fn test_inverse_physics_net_forward_sequence() {
        let device = Device::default();
        let model = InversePhysicsNet::new(&device);
        let seq = Tensor::<3>::ones([4, 20, 6], &device) * 0.5;
        let out = model.forward_sequence(seq);
        assert_eq!(out.shape().dims::<2>(), [4, 3]);
        for v in out.try_into_data().unwrap().try_to_vec::<f32>().unwrap() {
            assert!(v.is_finite(), "Inverse physics output contains non-finite values");
        }
    }

    #[test]
    fn test_secondary_motion_net_forward_sequence() {
        let device = Device::default();
        let model = SecondaryMotionNet::new(&device);
        let seq = Tensor::<3>::ones([4, 20, 9], &device) * 0.25;
        let out = model.forward_sequence(seq);
        assert_eq!(out.shape().dims::<2>(), [4, 4]);
        for v in out.try_into_data().unwrap().try_to_vec::<f32>().unwrap() {
            assert!(v.is_finite(), "Secondary motion output contains non-finite values");
        }
    }

    #[test]
    fn test_multibody_gnn_forward() {
        let device = Device::default();
        let model = MultiBodyGNN::new(&device);
        let states = Tensor::<3>::ones([2, 3, 13], &device) * 0.2;
        let deltas = model.forward(states);
        assert_eq!(deltas.shape().dims::<3>(), [2, 3, 13]);
        for v in deltas.try_into_data().unwrap().try_to_vec::<f32>().unwrap() {
            assert!(v.is_finite(), "MultiBodyGNN output contains non-finite values");
        }
    }

    #[test]
    fn test_cloth_mesh_gnn_forward() {
        let device = Device::default();
        let model = ClothMeshGNN::new(&device);
        let verts = Tensor::<3>::ones([2, 16, 10], &device) * 0.1;
        let edges = [[0, 1], [1, 2], [2, 3], [0, 4], [4, 8]];
        let deltas = model.forward(verts, &edges);
        assert_eq!(deltas.shape().dims::<3>(), [2, 16, 6]);
        for v in deltas.try_into_data().unwrap().try_to_vec::<f32>().unwrap() {
            assert!(v.is_finite(), "ClothMeshGNN output contains non-finite values");
        }
    }

    #[test]
    fn test_fluid_particle_gnn_forward() {
        let device = Device::default();
        let model = FluidParticleGNN::new(&device);
        let particles = Tensor::<3>::ones([2, 24, 10], &device) * 0.2;
        let deltas = model.forward(particles);
        assert_eq!(deltas.shape().dims::<3>(), [2, 24, 6]);
        for v in deltas.try_into_data().unwrap().try_to_vec::<f32>().unwrap() {
            assert!(v.is_finite(), "FluidParticleGNN output contains non-finite values");
        }
    }
}
