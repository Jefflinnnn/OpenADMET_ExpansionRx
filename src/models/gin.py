import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_add_pool, GraphNorm
from src.models.base import BaseMoleculeModel 

class GroupedGIN(BaseMoleculeModel):
    """
    Graph Isomorphism Network with Edge features (GINE) for multi-task ADMET prediction.
    
    Architecture:
    - Node/Edge projection layers
    - GINE trunk with residual connections and GraphNorm
    - Jumping Knowledge aggregation (concatenate all layers)
    - Optional ECFP fingerprint fusion
    - Task-grouped branches with specialized heads
    
    Improvements over baseline:
    - Fixed ECFP dimension mismatch bug
    - Residual connections in trunk layers
    - Dropout regularization in trunk
    - GraphNorm instead of BatchNorm (more stable for molecular graphs)
    - Explicit epsilon initialization for GIN aggregation
    """
    
    def __init__(
        self, 
        num_node_features, 
        num_edge_features,
        num_tasks=9, 
        hidden_dim=128, 
        trunk_layers=4,
        dropout=0.1,
        init_eps=0.0,
        **kwargs
    ):
        super().__init__(num_node_features, num_tasks, **kwargs)
        
        self.hidden_dim = hidden_dim
        self.trunk_layers = trunk_layers
        self.dropout = dropout
        
        # Store extra_feature_dim for branch input calculation
        self.extra_feature_dim = kwargs.get('extra_feature_dim', 0)
        
        # 1. Node Projection (Linear -> GraphNorm -> ELU -> Linear)
        self.node_proj = nn.Sequential(
            nn.Linear(num_node_features, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.node_proj_norm = GraphNorm(hidden_dim)
        
        # 2. Edge Projection (Crucial for GINE)
        self.edge_proj = None
        if num_edge_features > 0:
            self.edge_proj = nn.Sequential(
                nn.Linear(num_edge_features, hidden_dim),
                nn.ELU()
            )

        # 3. Extra Features Projection (For ECFP fingerprints)
        self.extra_proj = None
        if self.extra_feature_dim > 0:
            self.extra_proj = nn.Sequential(
                nn.Linear(self.extra_feature_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),  # LayerNorm works well for fingerprints
                nn.ELU(),
                nn.Dropout(dropout)
            )

        # 4. Trunk (GINE with residual connections)
        self.trunk_convs = nn.ModuleList()
        self.trunk_norms = nn.ModuleList()
        self.trunk_dropouts = nn.ModuleList()
        
        for i in range(trunk_layers):
            # GIN MLP: (1 + eps) * x + sum(neighbors)
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.ELU(),
                nn.Linear(hidden_dim * 2, hidden_dim)
            )
            # train_eps=True allows learning how much to weight self vs neighbors
            # Initialize eps to a small value for better initial gradients
            conv = GINEConv(mlp, train_eps=True)
            # Manually set initial eps value
            conv.eps.data.fill_(init_eps)
            
            self.trunk_convs.append(conv)
            self.trunk_norms.append(GraphNorm(hidden_dim))
            self.trunk_dropouts.append(nn.Dropout(dropout))

        # 5. Branches
        # Branch input: JK concat (hidden * (layers+1)) + optional ECFP embedding (hidden)
        jk_dim = hidden_dim * (trunk_layers + 1)  # +1 for initial projection
        ecfp_contrib = hidden_dim if self.extra_feature_dim > 0 else 0
        branch_input_dim = jk_dim + ecfp_contrib
        
        def build_branch():
            return nn.Sequential(
                nn.Linear(branch_input_dim, hidden_dim), 
                nn.LayerNorm(hidden_dim),
                nn.ELU(),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ELU()
            )

        self.branch_physchem = build_branch()
        self.branch_protein = build_branch() 
        self.branch_clearance = build_branch()
        self.branch_permeability = build_branch()

        # 6. Task Heads
        self.heads = nn.ModuleDict()
        head_input_dim = hidden_dim // 2
        
        # Group 1: PhysChem properties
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

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch

        # === Node Projection ===
        x = self.node_proj(x)
        x = self.node_proj_norm(x, batch)
        
        # === Edge Projection ===
        if self.edge_proj is not None and edge_attr is not None:
            edge_attr = self.edge_proj(edge_attr)
        else:
            # Fallback: create zero edge features if none provided
            if edge_attr is None:
                edge_attr = torch.zeros((edge_index.size(1), self.hidden_dim), device=x.device)

        # === Trunk with Jumping Knowledge ===
        # Store layer outputs for JK aggregation (including initial projection)
        layer_outputs = [global_add_pool(x, batch)]
        
        for conv, norm, drop in zip(self.trunk_convs, self.trunk_norms, self.trunk_dropouts):
            x_residual = x  # Save for residual connection
            
            # Message passing
            x = conv(x, edge_index, edge_attr=edge_attr)
            x = norm(x, batch)  # GraphNorm needs batch index
            x = F.elu(x)
            x = drop(x)
            
            # Residual connection
            x = x + x_residual
            
            # Collect pooled representation for this layer
            layer_outputs.append(global_add_pool(x, batch))
            
        # Jumping Knowledge: Concatenate all depths [Batch, Hidden * (Layers + 1)]
        trunk_embedding = torch.cat(layer_outputs, dim=1) 
        
        # === Integrate Extra Features (ECFP) ===
        if hasattr(data, 'extra_features') and self.extra_proj is not None:
            extra = data.extra_features
            # Handle shape variations
            if extra.dim() == 3:  # [Batch, 1, Dim]
                extra = extra.squeeze(1)
            
            extra_emb = self.extra_proj(extra)
            trunk_embedding = torch.cat([trunk_embedding, extra_emb], dim=1) 

        # === Task-Grouped Branches ===
        feat_physchem = self.branch_physchem(trunk_embedding)
        feat_protein = self.branch_protein(trunk_embedding) 
        feat_clearance = self.branch_clearance(trunk_embedding)
        feat_permeability = self.branch_permeability(trunk_embedding)

        # === Task Heads ===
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
