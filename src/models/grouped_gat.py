import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GlobalAttention, GraphNorm 
from src.models.base import BaseMoleculeModel 

class GroupedAttentionMPNN(BaseMoleculeModel):
    def __init__(
        self, 
        num_node_features, 
        num_edge_features,
        num_tasks=9, 
        hidden_dim=128, 
        heads=4,          
        trunk_layers=3, 
        **kwargs
    ):
        super().__init__(num_node_features, num_tasks, **kwargs)
        
        # 1. Projection
        self.node_proj = nn.Linear(num_node_features, hidden_dim)
        if num_edge_features > 0:
            self.edge_proj = nn.Linear(num_edge_features, hidden_dim)
        else:
            self.edge_proj = None

        # 2. Trunk (GAT)
        self.trunk_convs = nn.ModuleList()
        self.trunk_bns = nn.ModuleList() # GraphNorms now
        self.trunk_layers = trunk_layers # Save this count
        
        for _ in range(trunk_layers):
            self.trunk_convs.append(
                GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, 
                          edge_dim=hidden_dim if self.edge_proj else None,
                          dropout=0.1)
            )
            # GraphNorm is more stable for variable-sized molecular graphs than BatchNorm
            self.trunk_bns.append(GraphNorm(hidden_dim))

        # 3. Pooling
        # Note: We share the same attention mechanism for all layers
        gate_nn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), 
            nn.ReLU(), 
            nn.Linear(hidden_dim // 2, 1)
        )
        self.pool = GlobalAttention(gate_nn=gate_nn)

        # 4. Branches
        # Input dim is now (hidden_dim * trunk_layers) due to concatenation
        branch_input_dim = hidden_dim * trunk_layers
        
        def build_branch():
            return nn.Sequential(
                nn.Linear(branch_input_dim, hidden_dim), # Compresses the concatenated layers
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU()
            )

        self.branch_physchem = build_branch()
        self.branch_protein = build_branch() 
        self.branch_clearance = build_branch()
        self.branch_permeability = build_branch()

        # 5. Heads
        self.heads = nn.ModuleDict()
        head_input_dim = hidden_dim // 2
        
        # Group 1: PhysChem
        for name in ["LogD", "KSOL"]:
             self.heads[name] = nn.Linear(head_input_dim, 1)
        # Group 2: Protein
        for name in ["MPPB", "MBPB", "MGMB"]:
             self.heads[name] = nn.Linear(head_input_dim, 1)
        # Group 3: Clearance
        for name in ["HLM CLint", "MLM CLint"]:
             self.heads[name] = nn.Linear(head_input_dim, 1)
        # Group 4: Permeability
        for name in ["Caco-2 Permeability Papp A>B", "Caco-2 Permeability Efflux"]:
             self.heads[name] = nn.Linear(head_input_dim, 1)

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch

        # Projection
        x = self.node_proj(x)
        if self.edge_proj is not None and edge_attr is not None:
            edge_attr = self.edge_proj(edge_attr)
        else:
            edge_attr = None

        # Trunk with Jumping Knowledge Collection
        layer_outputs = [] # To store [h1, h2, h3]
        
        for conv, norm in zip(self.trunk_convs, self.trunk_bns):
            x_in = x
            x = conv(x, edge_index, edge_attr=edge_attr)
            x = norm(x, batch) # GraphNorm needs batch index
            x = F.elu(x)
            x = x + x_in
            
            # SAVE the state of the molecule at this depth
            layer_outputs.append(x)
        
        # Pooling Strategy: Pool EACH layer separately
        pooled_outputs = []
        for layer_x in layer_outputs:
            pooled_outputs.append(self.pool(layer_x, batch))
            
        # Concatenate: [Batch, Hidden*Layers]
        # This is the "Jumping Knowledge" - connecting all depths to the output
        trunk_embedding = torch.cat(pooled_outputs, dim=1) 

        # Branches
        feat_physchem = self.branch_physchem(trunk_embedding)
        feat_protein = self.branch_protein(trunk_embedding) 
        feat_clearance = self.branch_clearance(trunk_embedding)
        feat_permeability = self.branch_permeability(trunk_embedding)

        # Heads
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
                raise ValueError(f"Task '{task_name}' unassigned!")
            outputs.append(out)

        return torch.cat(outputs, dim=1)