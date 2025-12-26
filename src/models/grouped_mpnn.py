import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, global_mean_pool
from src.models.base import BaseMoleculeModel

# https://arxiv.org/pdf/1706.05098
# Hard parameter sharing with separate trunks for related endpoints.
class GroupedMPNN(BaseMoleculeModel):
    def __init__(
        self, 
        num_node_features, 
        num_tasks=9, 
        hidden_dim=128, 
        trunk_layers=3, 
        **kwargs
    ):
        super().__init__(num_node_features, num_tasks, **kwargs)
        
        # ---------------------------------------------------------
        # 1. THE SHARED TRUNK (GNN Encoder)
        # ---------------------------------------------------------
        # This processes the raw graph into a single vector per molecule
        self.trunk_convs = nn.ModuleList()
        self.trunk_convs.append(GCNConv(num_node_features, hidden_dim))
        for _ in range(trunk_layers - 1):
            self.trunk_convs.append(GCNConv(hidden_dim, hidden_dim))
            
        self.trunk_act = nn.ReLU()

        # ---------------------------------------------------------
        # 2. THE INTERMEDIATE BRANCHES
        # ---------------------------------------------------------
        # Branch A: Binding & Distribution (Hydrophobicity experts)
        self.branch_binding = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Branch B: Metabolism/Clearance (Reactivity experts)
        self.branch_clearance = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Branch C: Permeability (Transport experts - The "Outlier")
        self.branch_permeability = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        # ---------------------------------------------------------
        # 3. THE TASK-SPECIFIC HEADS 
        # ---------------------------------------------------------
        # We use a ModuleDict to map specific task names to their heads.
        # This ensures specific heads are used regardless of column order.
        self.heads = nn.ModuleDict()

        # Group 1: Binding Heads -> Connect to Branch A
        for name in ["LogD", "MPPB", "MBPB", "MGMB", "KSOL"]:
             self.heads[name] = nn.Linear(hidden_dim, 1)

        # Group 2: Clearance Heads -> Connect to Branch B
        for name in ["HLM CLint", "MLM CLint"]:
             self.heads[name] = nn.Linear(hidden_dim, 1)

        # Group 3: Permeability Heads -> Connect to Branch C
        for name in ["Caco-2 Permeability Papp A>B", "Caco-2 Permeability Efflux"]:
             self.heads[name] = nn.Linear(hidden_dim, 1)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # --- Step 1: Pass through Trunk (GNN) ---
        for conv in self.trunk_convs:
            x = conv(x, edge_index)
            x = self.trunk_act(x)
        
        # Global Pooling (Node embeddings -> Molecule embedding)
        trunk_embedding = global_mean_pool(x, batch)

        # --- Step 2: Pass through Branches ---
        feat_binding = self.branch_binding(trunk_embedding)
        feat_clearance = self.branch_clearance(trunk_embedding)
        feat_permeability = self.branch_permeability(trunk_embedding)

        # --- Step 3: Route to Heads ---
        # We must construct the output tensor in the EXACT order of self.task_names
        outputs = []
        
        for task_name in self.task_names:
            # Check which group this task belongs to and route input accordingly
            if task_name in ["LogD", "MPPB", "MBPB", "MGMB", "KSOL"]:
                # Use Binding Branch
                out = self.heads[task_name](feat_binding)
                
            elif task_name in ["HLM CLint", "MLM CLint"]:
                # Use Clearance Branch
                out = self.heads[task_name](feat_clearance)
                
            elif task_name in ["Caco-2 Permeability Papp A>B", "Caco-2 Permeability Efflux"]:
                # Use Permeability Branch
                out = self.heads[task_name](feat_permeability)
                
            else:
                # Fallback for unknown tasks (connect to trunk or raise error)
                # Ideally, add to self.heads dynamically or handle gracefully
                raise ValueError(f"Task {task_name} not assigned to a branch group!")

            outputs.append(out)

        # Concatenate into (batch_size, num_tasks)
        return torch.cat(outputs, dim=1)