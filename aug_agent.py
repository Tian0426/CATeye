import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_geometric.utils import to_dense_adj, dense_to_sparse
from torch_geometric.nn import SAGEConv


class FeatureAugmentationNet(nn.Module):
    """
    Feature augmentation network that learns to mask non-causal node attributes
    """
    def __init__(self, num_features, hidden_dim=64, temperature=0.2):
        super(FeatureAugmentationNet, self).__init__()
        self.num_features = num_features
        self.temperature = temperature
        
        self.feat_scorer = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_features),
        )
        
    def forward(self, x):
        """
        Args:
            x: Node features [N, F]
        Returns:
            causal_mask: Binary mask for causal features [N, F]
            spurious_mask: Binary mask for spurious features [N, F]
        """
        # Get feature importance scores
        feat_scores = self.feat_scorer(x)  # [N, F]
        
        # Apply Gumbel softmax for differentiable sampling
        if self.training:
            bias = 1e-8
            eps = (bias - (1 - bias)) * torch.rand_like(feat_scores) + (1 - bias)
            gumbel_noise = torch.log(eps) - torch.log(1 - eps)
            feat_logits = (feat_scores + gumbel_noise) / self.temperature
            causal_mask = torch.sigmoid(feat_logits)
        else:
            causal_mask = torch.sigmoid(feat_scores / self.temperature)
        
        # Spurious mask is the complement
        spurious_mask = 1.0 - causal_mask
        
        return causal_mask, spurious_mask


class SAGE_AllNodes(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        
        self.convs = torch.nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        self.convs.append(SAGEConv(hidden_channels, hidden_channels))
     
    def forward(self, x, adjs, return_all_embeddings=True):

        if hasattr(adjs[0], 'edge_index'):  
            edge_indices = [adj.edge_index for adj in adjs]  
        if isinstance(adjs[0], tuple):  # tuple object (causal adj)
            edge_indices = [adj[0] for adj in adjs]  

        full_edge_index = torch.cat(edge_indices, dim=1)

        for i, (_, _, size) in enumerate(adjs):
            if i == 0:
                x = self.convs[0](x, full_edge_index)
                x = torch.relu(x)
            elif i == 1:
                x = self.convs[1](x, full_edge_index)

        return x
        
class EdgeAugmentationNet_GNN(nn.Module):
    """
    Edge augmentation network that learns to remove edges
    """
    def __init__(self, num_features, hidden_dim=64, temperature=0.2):
        super(EdgeAugmentationNet_GNN, self).__init__()
        self.num_features = num_features
        self.temperature = temperature
        
        self.convs = SAGE_AllNodes(num_features, hidden_dim)
        # Edge importance scorer based on node features
        self.edge_scorer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # Concatenated node features
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        
    def get_edge_features(self, x, edge_index):
        """
        Get edge features by concatenating source and target node features
        """
        src_features = x[edge_index[0]]  # Source node features
        tgt_features = x[edge_index[1]]  # Target node features
        edge_features = torch.cat([src_features, tgt_features], dim=1)  # [E, 2F]
        return edge_features
    
    def forward(self, x, adjs):
        """
        Args:
            x: Node features [N, F]
            edge_index: Edge indices [2, E]
        Returns:
            causal_mask: Binary mask for causal edges [E]
            spurious_mask: Binary mask for spurious edges [E]
        """
        embeddings = self.convs(x, adjs)

        causal_mask_all = []
        spurious_mask_all = []
        for i, adj in enumerate(adjs):
            edge_index, edge_attr, size = adj
            edge_features = self.get_edge_features(embeddings, edge_index)
            edge_scores = self.edge_scorer(edge_features).squeeze(-1)  # [E]
            # Apply Gumbel softmax for differentiable sampling
            if self.training:
                bias = 1e-8
                eps = (bias - (1 - bias)) * torch.rand_like(edge_scores) + (1 - bias)
                gumbel_noise = torch.log(eps) - torch.log(1 - eps)
                feat_logits = (edge_scores + gumbel_noise) / self.temperature
                causal_mask = torch.sigmoid(feat_logits)
            else:
                causal_mask = torch.sigmoid(edge_scores / self.temperature)
            
            # Spurious mask is the complement
            spurious_mask = 1.0 - causal_mask
            causal_mask_all.append(causal_mask)
            spurious_mask_all.append(spurious_mask)
        
        return causal_mask_all, spurious_mask_all
    

class AugAgent_GNN(nn.Module):
    """
    Augmentation agent that combines feature masking and edge removal
    """
    def __init__(self, args, model, data, num_features, feat_temperature=0.2, edge_temperature=0.2, 
                 f_unmask_p=0.5, e_unmask_p=0.5, device='cpu'):
        super(AugAgent_GNN, self).__init__()
        self.args = args
        self.model = model
        self.data = data
        self.num_features = num_features
        self.f_unmask_p=f_unmask_p
        self.e_unmask_p=e_unmask_p
        self.device = device
        
        # Initialize augmentation networks
        self.feat_augnet = FeatureAugmentationNet(
            num_features=num_features,
            temperature=feat_temperature
        ).to(device)
        
        self.edge_augnet = EdgeAugmentationNet_GNN(
            num_features=num_features,
            temperature=edge_temperature
        ).to(device)
        
    def feat_aug(self, x):
        """
        Feature augmentation through learned masking
        Args:
            x: Node features [N, F]
        Returns:
            causal_x: Features with spurious features masked
            spur_x: Features with causal features masked
        """
        causal_mask, spurious_mask = self.feat_augnet(x)
        # self.causal_feat_mask, self.spurious_feat_mask = causal_mask, spurious_mask
        causal_feat_mask = causal_mask > self.f_unmask_p  # Threshold for keeping edges
        spurious_feat_mask = spurious_mask > self.f_unmask_p
        self.causal_feat_mask, self.spurious_feat_mask = causal_feat_mask, spurious_feat_mask
        # print('% causal feat', causal_feat_mask.detach().cpu().numpy().astype(int).mean(1))
        
        
        causal_x = x * causal_mask
        spur_x = x * spurious_mask
            
        return causal_x, spur_x
    
    def edge_aug(self, x, adjs):
        """
        Edge augmentation through learned edge removal
        Args:
            x: Node features [N, F]
            adjs: List of adjacency information [(edge_index, edge_attr, size), ...]
        Returns:
            causal_adjs: Adjacencies with spurious edges removed
            spur_adjs: Adjacencies with causal edges removed
        """
        causal_adjs = []
        spur_adjs = []
        self.causal_edge_mask = []
            
        # Get edge masks
        causal_mask_all, spurious_mask_all = self.edge_augnet(x, adjs)
        self.causal_edge_mask = causal_mask_all

        for i, adj in enumerate(adjs):
            edge_index, edge_attr, size = adj
            
            causal_edge_mask = causal_mask_all[i] > self.e_unmask_p  # Threshold for keeping edges
            spurious_edge_mask = spurious_mask_all[i] > self.e_unmask_p
            # print('% causal edge', causal_edge_mask.detach().cpu().numpy().astype(int).mean())
            
            # Create causal adjacency (keep causal edges)
            causal_edge_index = edge_index[:, causal_edge_mask]
            causal_edge_attr = edge_attr[causal_edge_mask] if edge_attr is not None else None
            causal_adjs.append((causal_edge_index, causal_edge_attr, size))
            
            # Create spurious adjacency (keep spurious edges) 
            spur_edge_index = edge_index[:, spurious_edge_mask]
            spur_edge_attr = edge_attr[spurious_edge_mask] if edge_attr is not None else None
            spur_adjs.append((spur_edge_index, spur_edge_attr, size))
        
        return causal_adjs, spur_adjs
    
    
    def forward(self, x, adjs):
        """
        Forward pass with augmentation
        """
        # Apply augmentations
        causal_x, spur_x = self.feat_aug(x)
        causal_adjs, spur_adjs = self.edge_aug(causal_x, adjs) # TODO use causal_x or x
        
        # Get predictions for both views
        causal_pred = self.model(causal_x, causal_adjs)
        spur_pred = self.model(spur_x, spur_adjs)
        
        return causal_pred, spur_pred, causal_x, spur_x, causal_adjs, spur_adjs
    
