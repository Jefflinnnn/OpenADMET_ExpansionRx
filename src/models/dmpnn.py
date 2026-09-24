"""
Directed Message Passing Neural Network (D-MPNN) for molecular property prediction.

This implementation follows the Chemprop architecture with key innovations:
1. Bond-centric message passing (messages flow between directed bonds, not atoms)
2. Reverse bond exclusion (prevents message echoing)
3. Evolving bond hidden states
4. Task-grouped prediction heads for multi-task ADMET

Reference: Yang et al. "Analyzing Learned Molecular Representations for Property Prediction"
           https://pubs.acs.org/doi/10.1021/acs.jcim.9b00237
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_add_pool, global_mean_pool
from torch_geometric.utils import to_dense_adj
from src.models.base import BaseMoleculeModel


class DMPNNConv(nn.Module):
    """
    Single D-MPNN message passing layer.
    
    Key difference from standard GNN:
    - Messages pass between DIRECTED BONDS, not atoms
    - Each bond v→w aggregates messages from all incoming bonds to v, EXCEPT w→v
    """
    
    def __init__(self, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # Message function: transforms aggregated incoming messages
        self.W_m = nn.Linear(hidden_dim, hidden_dim, bias=False)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self, 
        bond_hidden: torch.Tensor,      # [num_bonds, hidden_dim] - current bond states
        a2b: torch.Tensor,              # [num_atoms, max_bonds] - atom to outgoing bonds
        b2a: torch.Tensor,              # [num_bonds] - bond to destination atom
        b2revb: torch.Tensor,           # [num_bonds] - bond to its reverse bond index
    ) -> torch.Tensor:
        """
        Perform one D-MPNN message passing step.
        
        For each bond v→w:
        1. Find all bonds u→v (incoming to source atom v)
        2. Exclude the reverse bond w→v
        3. Sum their hidden states
        4. Apply message function
        """
        num_bonds = bond_hidden.size(0)
        
        # For each bond, get hiddenstates of all incoming bonds to source atom (excluding reverse)
        # Step 1: Get source atom for each bond
        # bond v→w has source atom v, which is b2a of the REVERSE bond
        source_atoms = b2a[b2revb]  # [num_bonds] - source atom for each bond
        
        # Step 2: For each bond, sum hidden states of incoming bonds to source (excluding reverse)
        # We use a2b to get outgoing bonds from source atom
        # But we want INCOMING bonds, so we need to use reverse mapping
        
        # Efficient implementation: aggregate then subtract reverse
        # message = sum of all incoming bonds - reverse bond hidden state
        
        # Scatter incoming bonds to atoms
        atom_messages = torch.zeros(
            b2a.max() + 1, self.hidden_dim, 
            device=bond_hidden.device, dtype=bond_hidden.dtype
        )
        atom_messages.scatter_add_(0, b2a.unsqueeze(-1).expand(-1, self.hidden_dim), bond_hidden)
        
        # Get message for each bond (sum of incoming to source) - subtract reverse
        incoming_sum = atom_messages[source_atoms]  # [num_bonds, hidden_dim]
        reverse_hidden = bond_hidden[b2revb]        # [num_bonds, hidden_dim]
        
        # Key D-MPNN innovation: exclude reverse bond
        message = incoming_sum - reverse_hidden
        
        # Apply message function
        bond_hidden_new = F.relu(bond_hidden + self.W_m(message))
        bond_hidden_new = self.dropout(bond_hidden_new)
        
        return bond_hidden_new


class DMPNN(BaseMoleculeModel):
    """
    Directed Message Passing Neural Network for multi-task ADMET prediction.
    
    Architecture:
    1. Initial atom and bond feature encoding
    2. D-MPNN message passing (bond-centric, excludes reverse bonds)
    3. Bond-to-atom aggregation
    4. Graph readout (sum pooling)
    5. Task-grouped FFN branches
    6. Per-task prediction heads
    
    This follows the Chemprop architecture but with multi-task grouped heads.
    """
    
    def __init__(
        self,
        num_node_features: int,
        num_edge_features: int,
        num_tasks: int = 9,
        hidden_dim: int = 300,  # Chemprop default
        num_layers: int = 3,    # Chemprop default (depth)
        dropout: float = 0.0,
        aggregation: str = "mean",  # "sum" or "mean"
        **kwargs
    ):
        super().__init__(num_node_features, num_tasks, **kwargs)
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout_rate = dropout
        self.aggregation = aggregation
        
        # Store extra_feature_dim for ECFP integration
        self.extra_feature_dim = kwargs.get('extra_feature_dim', 0)
        
        # === Initial Encoders ===
        # Atom features → hidden
        self.atom_encoder = nn.Sequential(
            nn.Linear(num_node_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Bond features + source atom features → initial bond hidden state
        # In D-MPNN, initial bond state includes info from source atom
        self.bond_encoder = nn.Sequential(
            nn.Linear(num_node_features + num_edge_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # === D-MPNN Layers ===
        self.mpnn_layers = nn.ModuleList([
            DMPNNConv(hidden_dim, dropout) for _ in range(num_layers)
        ])
        
        # === Readout ===
        # Bond-to-atom aggregation + atom features
        self.readout_linear = nn.Linear(hidden_dim * 2, hidden_dim)
        
        # === ECFP Integration (Optional) ===
        if self.extra_feature_dim > 0:
            self.extra_proj = nn.Sequential(
                nn.Linear(self.extra_feature_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            branch_input_dim = hidden_dim * 2  # mol + ecfp
        else:
            self.extra_proj = None
            branch_input_dim = hidden_dim
        
        # === Task-Grouped Branches ===
        def build_branch():
            return nn.Sequential(
                nn.Linear(branch_input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU()
            )
        
        self.branch_physchem = build_branch()      # LogD, KSOL
        self.branch_protein = build_branch()       # MPPB, MBPB, MGMB
        self.branch_clearance = build_branch()     # HLM CLint, MLM CLint
        self.branch_permeability = build_branch()  # Caco-2 Papp, Efflux
        
        # === Task Heads ===
        head_input_dim = hidden_dim // 2
        self.heads = nn.ModuleDict()
        
        for name in ["LogD", "KSOL"]:
            self.heads[name] = nn.Linear(head_input_dim, 1)
        for name in ["MPPB", "MBPB", "MGMB"]:
            self.heads[name] = nn.Linear(head_input_dim, 1)
        for name in ["HLM CLint", "MLM CLint"]:
            self.heads[name] = nn.Linear(head_input_dim, 1)
        for name in ["Caco-2 Permeability Papp A>B", "Caco-2 Permeability Efflux"]:
            self.heads[name] = nn.Linear(head_input_dim, 1)
    
    def _build_message_passing_tensors(self, edge_index, batch, num_atoms):
        """
        Build the tensors needed for D-MPNN message passing.
        
        Returns:
            b2a: bond to destination atom mapping [num_bonds]
            b2revb: bond to reverse bond index [num_bonds]
        """
        # edge_index: [2, num_edges] where edge_index[0] = source, edge_index[1] = dest
        src, dst = edge_index[0], edge_index[1]
        num_bonds = src.size(0)
        
        # b2a: each bond points to its destination atom
        b2a = dst
        
        # b2revb: find reverse bond for each bond
        # For bond (u,v), find the index of bond (v,u)
        b2revb = torch.zeros(num_bonds, dtype=torch.long, device=edge_index.device)
        
        # Create edge dictionary for fast lookup
        # This is O(E) construction, O(E) lookup total
        edge_to_idx = {}
        for i in range(num_bonds):
            edge_to_idx[(src[i].item(), dst[i].item())] = i
        
        for i in range(num_bonds):
            reverse_edge = (dst[i].item(), src[i].item())
            if reverse_edge in edge_to_idx:
                b2revb[i] = edge_to_idx[reverse_edge]
            else:
                # Self-loop or no reverse (shouldn't happen in molecular graphs)
                b2revb[i] = i
        
        return b2a, b2revb
    
    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        
        num_atoms = x.size(0)
        num_bonds = edge_index.size(1)
        
        # Handle missing edge features
        if edge_attr is None:
            edge_attr = torch.zeros(num_bonds, 1, device=x.device)
        
        # === Build Message Passing Tensors ===
        b2a, b2revb = self._build_message_passing_tensors(edge_index, batch, num_atoms)
        
        # === Initial Encoding ===
        # Atom features
        atom_hidden = self.atom_encoder(x)  # [num_atoms, hidden_dim]
        
        # Bond features: concatenate source atom features + edge features
        src_atoms = edge_index[0]
        src_atom_features = x[src_atoms]  # [num_bonds, num_node_features]
        bond_input = torch.cat([src_atom_features, edge_attr], dim=-1)
        bond_hidden = self.bond_encoder(bond_input)  # [num_bonds, hidden_dim]
        
        # === D-MPNN Message Passing ===
        for layer in self.mpnn_layers:
            bond_hidden = layer(bond_hidden, None, b2a, b2revb)
        
        # === Bond-to-Atom Aggregation ===
        # Aggregate incoming bond messages to each atom
        atom_from_bonds = torch.zeros(
            num_atoms, self.hidden_dim,
            device=bond_hidden.device, dtype=bond_hidden.dtype
        )
        atom_from_bonds.scatter_add_(
            0, 
            b2a.unsqueeze(-1).expand(-1, self.hidden_dim), 
            bond_hidden
        )
        
        # Final atom representation: original encoding + aggregated bonds
        atom_features = torch.cat([atom_hidden, atom_from_bonds], dim=-1)
        atom_features = F.relu(self.readout_linear(atom_features))
        
        # === Graph Readout ===
        if self.aggregation == "sum":
            mol_repr = global_add_pool(atom_features, batch)
        else:
            mol_repr = global_mean_pool(atom_features, batch)
        
        # === ECFP Integration ===
        if hasattr(data, 'extra_features') and self.extra_proj is not None:
            extra = data.extra_features
            if extra.dim() == 3:
                extra = extra.squeeze(1)
            extra_emb = self.extra_proj(extra)
            mol_repr = torch.cat([mol_repr, extra_emb], dim=-1)
        
        # === Task-Grouped Branches ===
        feat_physchem = self.branch_physchem(mol_repr)
        feat_protein = self.branch_protein(mol_repr)
        feat_clearance = self.branch_clearance(mol_repr)
        feat_permeability = self.branch_permeability(mol_repr)
        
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
