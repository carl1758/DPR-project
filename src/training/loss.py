import torch
import torch.nn as nn


class DPRLoss(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, queries: torch.tensor, documents: torch.tensor):
        """
        @param queries: batch_size x embedding_dim
        @param documents: batch_size x embedding_dim

        Computes cross entropy between the query 

        Returns: A 1d torch tensor 
        """
        criterion = nn.CrossEntropyLoss()
        scores = queries @ documents.T
        targets = torch.arange(queries.shape[0], device=queries.device)
        return criterion(scores, targets) 

        
