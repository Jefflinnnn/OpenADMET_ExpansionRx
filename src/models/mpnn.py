import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool

from src.models.base import BaseMoleculeModel

class MultiTaskMoleculeModel(BaseMoleculeModel):
    """GCN-based model - only implements forward()"""
    
    def __init__(self, num_node_features, num_tasks=9, lr=0.001, loss_type="mse"):
        super().__init__(num_node_features, num_tasks, lr, loss_type)
        
        self.conv1 = GCNConv(num_node_features, 64)
        self.conv2 = GCNConv(64, 128)
        self.fc_hidden = nn.Linear(128, 64)
        self.head = nn.Linear(64, num_tasks)

    def forward(self, data):
        """Only architecture-specific code here"""
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = global_mean_pool(x, batch)
        x = F.relu(self.fc_hidden(x))
        return self.head(x)