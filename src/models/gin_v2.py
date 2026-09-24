"""
GIN v2: Enhanced Graph Isomorphism Network for ADMET Prediction

Key Improvements over v1:
1. Cross-Attention ECFP Fusion - GNN embedding attends to fingerprint bits
2. Attention-Weighted Jumping Knowledge - Learnable layer importance
3. Multi-Head Readout - Sum + Mean + Max + Attention pooling
4. Edge Feature Updates - Dynamic bond representations
5. Virtual Node - Global molecular context injection
6. Improved Optimizer - AdamW + CosineAnnealing with warmup
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_add_pool, global_mean_pool, global_max_pool, GlobalAttention, GraphNorm
from torch_geometric.utils import add_self_loops
from src.models.base import BaseMoleculeModel


class EdgeUpdateNetwork(nn.Module):
    """Updates edge features based on adjacent node representations."""
    
    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int):
        super().__init__()
        # Input: [node_i, node_j, edge_attr] -> Output: updated edge_attr
        self.mlp = nn.Sequential(
            nn.Linear(node_dim * 2 + edge_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, edge_dim)
        )
    
    def forward(self, x, edge_index, edge_attr):
        row, col = edge_index
        # Concatenate source node, target node, and edge features
        edge_input = torch.cat([x[row], x[col], edge_attr], dim=-1)
        return self.mlp(edge_input)


class VirtualNodeLayer(nn.Module):
    """
    Implements a Virtual Node that aggregates global information.
    After each GNN layer, the virtual node collects from all nodes,
    then broadcasts back to all nodes.
    """
    
    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        # Aggregate: all nodes -> virtual node
        self.aggregate_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout)
        )
        # Broadcast: virtual node -> all nodes
        self.broadcast_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout)
        )
        
    def forward(self, x, vn_emb, batch):
        """
        Args:
            x: Node features [N, H]
            vn_emb: Virtual node embedding [B, H]
            batch: Batch assignment [N]
        Returns:
            Updated x, updated vn_emb
        """
        # Aggregate: Mean pool all nodes per graph -> update virtual node
        graph_agg = global_mean_pool(x, batch)  # [B, H]
        vn_emb = vn_emb + self.aggregate_mlp(graph_agg)
        
        # Broadcast: Add virtual node features to all nodes
        x = x + self.broadcast_mlp(vn_emb[batch])
        
        return x, vn_emb


class CrossAttentionFusion(nn.Module):
    """
    Cross-attention module where GNN embedding queries ECFP representation.
    Allows the model to attend to relevant fingerprint bits based on graph structure.
    """
    
    def __init__(self, gnn_dim: int, ecfp_dim: int, hidden_dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        # Project GNN embedding to query
        self.q_proj = nn.Linear(gnn_dim, hidden_dim)
        # Project ECFP to key and value
        self.k_proj = nn.Linear(ecfp_dim, hidden_dim)
        self.v_proj = nn.Linear(ecfp_dim, hidden_dim)
        
        # Output projection
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # Gate to control fusion strength
        self.gate = nn.Sequential(
            nn.Linear(gnn_dim + hidden_dim, 1),
            nn.Sigmoid()
        )
        
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, gnn_emb: torch.Tensor, ecfp_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            gnn_emb: [B, gnn_dim] - Graph neural network embedding
            ecfp_emb: [B, ecfp_dim] - ECFP fingerprint embedding
        Returns:
            [B, hidden_dim] - Fused representation
        """
        B = gnn_emb.size(0)
        
        # Project to Q, K, V
        Q = self.q_proj(gnn_emb).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, 1, D]
        K = self.k_proj(ecfp_emb).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, 1, D]
        V = self.v_proj(ecfp_emb).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, 1, D]
        
        # Scaled dot-product attention
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)  # [B, H, 1, 1]
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)  # [B, H, 1, D]
        
        # Reshape and project
        attn_output = attn_output.transpose(1, 2).reshape(B, -1)  # [B, hidden_dim]
        attn_output = self.out_proj(attn_output)
        attn_output = self.dropout(attn_output)
        
        # Gated fusion: control how much ECFP info to inject
        gate_input = torch.cat([gnn_emb, attn_output], dim=-1)
        gate_value = self.gate(gate_input)
        
        # Fused output (residual from ECFP attention)
        fused = gate_value * attn_output
        
        return self.layer_norm(fused)


class AttentionJumpingKnowledge(nn.Module):
    """
    Learnable aggregation of layer representations.
    Uses attention to weight the importance of each GNN layer.
    """
    
    def __init__(self, hidden_dim: int, num_layers: int):
        super().__init__()
        self.num_layers = num_layers
        
        # Learn attention scores for each layer
        self.layer_attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.Tanh(),
            nn.Linear(hidden_dim // 4, 1)
        )
        
    def forward(self, layer_outputs: list) -> torch.Tensor:
        """
        Args:
            layer_outputs: List of [B, H] tensors, one per layer
        Returns:
            [B, H] - Attention-weighted aggregation
        """
        # Stack: [B, L, H]
        stacked = torch.stack(layer_outputs, dim=1)
        B, L, H = stacked.shape
        
        # Compute attention weights per layer: [B, L, 1]
        attn_scores = self.layer_attn(stacked)
        attn_weights = F.softmax(attn_scores, dim=1)
        
        # Weighted sum: [B, H]
        output = (stacked * attn_weights).sum(dim=1)
        
        return output


class MultiHeadReadout(nn.Module):
    """
    Combines multiple pooling strategies for richer graph-level representation.
    - Sum: Captures "amount" of features (size-sensitive)
    - Mean: Normalized representation (size-invariant)
    - Max: Captures most prominent features
    - Attention: Learnable importance weighting
    """
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        # Attention pooling gate
        self.attn_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
        self.attn_pool = GlobalAttention(gate_nn=self.attn_gate)
        
        # Combine 4 pooling methods: output is 4 * hidden_dim
        self.output_dim = hidden_dim * 4
        
    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Node features [N, H]
            batch: Batch assignment [N]
        Returns:
            [B, 4*H] - Concatenated multi-head pooling
        """
        pool_sum = global_add_pool(x, batch)
        pool_mean = global_mean_pool(x, batch)
        pool_max = global_max_pool(x, batch)
        pool_attn = self.attn_pool(x, batch)
        
        return torch.cat([pool_sum, pool_mean, pool_max, pool_attn], dim=-1)


class GroupedGINv2(BaseMoleculeModel):
    """
    Enhanced Graph Isomorphism Network (v2) for multi-task ADMET prediction.
    
    Improvements:
    - Cross-attention ECFP fusion
    - Attention-weighted Jumping Knowledge
    - Multi-head readout (sum/mean/max/attention)
    - Edge feature updates each layer
    - Virtual node for global context
    - AdamW optimizer with cosine annealing
    """
    
    def __init__(
        self, 
        num_node_features: int,
        num_edge_features: int,
        num_tasks: int = 9, 
        hidden_dim: int = 256,
        trunk_layers: int = 5,
        dropout: float = 0.1,
        use_virtual_node: bool = True,
        use_edge_updates: bool = True,
        num_attn_heads: int = 4,
        warmup_epochs: int = 5,
        **kwargs
    ):
        super().__init__(num_node_features, num_tasks, **kwargs)
        
        self.hidden_dim = hidden_dim
        self.trunk_layers = trunk_layers
        self.dropout = dropout
        self.use_virtual_node = use_virtual_node
        self.use_edge_updates = use_edge_updates
        self.warmup_epochs = warmup_epochs
        
        # Store extra_feature_dim for ECFP handling
        self.extra_feature_dim = kwargs.get('extra_feature_dim', 0)
        
        # ============================================================
        # 1. Input Projections
        # ============================================================
        self.node_proj = nn.Sequential(
            nn.Linear(num_node_features, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.node_proj_norm = GraphNorm(hidden_dim)
        
        # Edge projection
        self.edge_proj = None
        if num_edge_features > 0:
            self.edge_proj = nn.Sequential(
                nn.Linear(num_edge_features, hidden_dim),
                nn.ELU()
            )
        
        # ECFP projection (will be used by cross-attention)
        self.ecfp_proj = None
        if self.extra_feature_dim > 0:
            self.ecfp_proj = nn.Sequential(
                nn.Linear(self.extra_feature_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ELU(),
                nn.Dropout(dropout)
            )
        
        # Virtual node embedding (learnable)
        if use_virtual_node:
            self.vn_embedding = nn.Embedding(1, hidden_dim)
            self.vn_layers = nn.ModuleList([
                VirtualNodeLayer(hidden_dim, dropout) for _ in range(trunk_layers)
            ])
        
        # ============================================================
        # 2. GNN Trunk
        # ============================================================
        self.trunk_convs = nn.ModuleList()
        self.trunk_norms = nn.ModuleList()
        self.trunk_dropouts = nn.ModuleList()
        
        if use_edge_updates:
            self.edge_updates = nn.ModuleList()
        
        for i in range(trunk_layers):
            # GIN MLP
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.ELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, hidden_dim)
            )
            conv = GINEConv(mlp, train_eps=True)
            conv.eps.data.fill_(0.0)
            
            self.trunk_convs.append(conv)
            self.trunk_norms.append(GraphNorm(hidden_dim))
            self.trunk_dropouts.append(nn.Dropout(dropout))
            
            if use_edge_updates:
                self.edge_updates.append(
                    EdgeUpdateNetwork(hidden_dim, hidden_dim, hidden_dim)
                )
        
        # ============================================================
        # 3. Readout & Aggregation
        # ============================================================
        self.multi_head_readout = MultiHeadReadout(hidden_dim)
        self.jk_aggregator = AttentionJumpingKnowledge(
            hidden_dim=self.multi_head_readout.output_dim,  # 4 * hidden_dim
            num_layers=trunk_layers + 1  # +1 for initial projection
        )
        
        # ============================================================
        # 4. ECFP Cross-Attention Fusion
        # ============================================================
        # JK output dim = 4 * hidden_dim (from multi-head readout)
        jk_output_dim = self.multi_head_readout.output_dim
        
        if self.extra_feature_dim > 0:
            self.ecfp_fusion = CrossAttentionFusion(
                gnn_dim=jk_output_dim,
                ecfp_dim=hidden_dim,  # After projection
                hidden_dim=hidden_dim,
                num_heads=num_attn_heads
            )
            branch_input_dim = jk_output_dim + hidden_dim
        else:
            self.ecfp_fusion = None
            branch_input_dim = jk_output_dim
        
        # ============================================================
        # 5. Task-Grouped Branches
        # ============================================================
        def build_branch():
            return nn.Sequential(
                nn.Linear(branch_input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ELU(),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim // 2, hidden_dim // 4),
                nn.ELU()
            )
        
        self.branch_physchem = build_branch()
        self.branch_protein = build_branch()
        self.branch_clearance = build_branch()
        self.branch_permeability = build_branch()
        
        # ============================================================
        # 6. Task Heads
        # ============================================================
        self.heads = nn.ModuleDict()
        head_input_dim = hidden_dim // 4
        
        # Group 1: PhysChem
        for name in ["LogD", "KSOL"]:
            self.heads[name] = nn.Linear(head_input_dim, 1)
        # Group 2: Protein binding
        for name in ["MPPB", "MBPB", "MGMB"]:
            self.heads[name] = nn.Linear(head_input_dim, 1)
        # Group 3: Metabolic clearance
        for name in ["HLM CLint", "MLM CLint"]:
            self.heads[name] = nn.Linear(head_input_dim, 1)
        # Group 4: Permeability
        for name in ["Caco-2 Permeability Papp A>B", "Caco-2 Permeability Efflux"]:
            self.heads[name] = nn.Linear(head_input_dim, 1)
        
        # Weight initialization
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with Xavier/Glorot for better gradient flow."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        
        # ============================================================
        # 1. Input Projection
        # ============================================================
        x = self.node_proj(x)
        x = self.node_proj_norm(x, batch)
        
        # Edge projection
        if self.edge_proj is not None and edge_attr is not None:
            edge_attr = self.edge_proj(edge_attr)
        elif edge_attr is None:
            edge_attr = torch.zeros((edge_index.size(1), self.hidden_dim), device=x.device)
        
        # Initialize virtual node
        if self.use_virtual_node:
            batch_size = batch.max().item() + 1
            vn_emb = self.vn_embedding.weight.expand(batch_size, -1)  # [B, H]
        
        # ============================================================
        # 2. GNN Trunk with Jumping Knowledge Collection
        # ============================================================
        # Multi-head readout on initial projection
        layer_outputs = [self.multi_head_readout(x, batch)]
        
        for i, (conv, norm, drop) in enumerate(zip(self.trunk_convs, self.trunk_norms, self.trunk_dropouts)):
            x_residual = x
            
            # Optional: Update edge features
            if self.use_edge_updates:
                edge_attr = edge_attr + self.edge_updates[i](x, edge_index, edge_attr)
            
            # Message passing
            x = conv(x, edge_index, edge_attr=edge_attr)
            x = norm(x, batch)
            x = F.elu(x)
            x = drop(x)
            
            # Residual connection
            x = x + x_residual
            
            # Virtual node update
            if self.use_virtual_node:
                x, vn_emb = self.vn_layers[i](x, vn_emb, batch)
            
            # Collect multi-head pooled representation
            layer_outputs.append(self.multi_head_readout(x, batch))
        
        # ============================================================
        # 3. Jumping Knowledge Aggregation (Attention-weighted)
        # ============================================================
        trunk_embedding = self.jk_aggregator(layer_outputs)  # [B, 4*H]
        
        # ============================================================
        # 4. ECFP Cross-Attention Fusion
        # ============================================================
        if self.ecfp_proj is not None and self.ecfp_fusion is not None:
            # ECFP is expected based on model config
            if hasattr(data, 'extra_features') and data.extra_features is not None:
                extra = data.extra_features
                if extra.dim() == 3:
                    extra = extra.squeeze(1)
            else:
                # Create zero tensor if ECFP not present but expected
                batch_size = trunk_embedding.size(0)
                extra = torch.zeros(batch_size, self.extra_feature_dim, device=trunk_embedding.device)
            
            # Project ECFP
            ecfp_emb = self.ecfp_proj(extra)  # [B, H]
            
            # Cross-attention fusion
            fused_ecfp = self.ecfp_fusion(trunk_embedding, ecfp_emb)  # [B, H]
            
            # Concatenate GNN + fused ECFP
            trunk_embedding = torch.cat([trunk_embedding, fused_ecfp], dim=-1)
        
        # ============================================================
        # 5. Task-Grouped Branches
        # ============================================================
        feat_physchem = self.branch_physchem(trunk_embedding)
        feat_protein = self.branch_protein(trunk_embedding)
        feat_clearance = self.branch_clearance(trunk_embedding)
        feat_permeability = self.branch_permeability(trunk_embedding)
        
        # ============================================================
        # 6. Task Heads
        # ============================================================
        outputs = []
        for task_name in self.task_names:
            if task_name in ["LogD", "KSOL"]:
                out = self.heads[task_name](feat_physchem)
            elif task_name in ["MPPB", "MBPB", "MGMB"]:
                out = self.heads[task_name](feat_protein)
            elif task_name in ["HLM CLint", "MLM CLint"]:
                out = self.heads[task_name](feat_clearance)
            elif task_name in ["Caco-2 Permeability Papp A>B", "Caco-2 Permeability Efflux"]:
                out = self.heads[task_name](feat_permeability)
            else:
                raise ValueError(f"Task '{task_name}' not assigned to any branch!")
            outputs.append(out)
        
        return torch.cat(outputs, dim=1)
    
    def configure_optimizers(self):
        """AdamW with cosine annealing and linear warmup."""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.lr,
            weight_decay=0.01,
            betas=(0.9, 0.999)
        )
        
        # Cosine annealing with warmup
        # We'll use a lambda scheduler that handles warmup
        def lr_lambda(epoch):
            if epoch < self.warmup_epochs:
                # Linear warmup
                return (epoch + 1) / self.warmup_epochs
            else:
                # Cosine decay after warmup
                progress = (epoch - self.warmup_epochs) / max(1, self.trainer.max_epochs - self.warmup_epochs)
                return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)).item())
        
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1
            }
        }
