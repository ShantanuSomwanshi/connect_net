import torch
import torch.nn as nn
from .spatial_encoding import SpatialPositionalEncoding2D

class ConnectNetTransformer(nn.Module):
    def __init__(self, d_model=128, n_heads=8, n_layers=4, d_ff=512, dropout=0.1):
        super(ConnectNetTransformer, self).__init__()
        
        # Token Embedding (0: Empty, 1: P1, 2: P2)
        self.token_embed = nn.Embedding(3, d_model)
        
        # 2D Spatial Positional Encoding
        self.spatial_pos = SpatialPositionalEncoding2D(d_model)
        
        # Transformer Encoder Blocks
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff, 
            dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # Policy Head: Predicts the best move
        self.policy_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 7)
        )
        
        # Value Head: Predicts the board strength
        self.value_head = nn.Sequential(
            nn.Linear(d_model * 42, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
            nn.Tanh()
        )

    def forward(self, board_state):
        x = self.token_embed(board_state)
        x = self.spatial_pos(x)
        x = self.transformer_encoder(x)
        
        policy_logits = self.policy_head(x.mean(dim=1))
        value = self.value_head(x.view(x.size(0), -1))
        
        return policy_logits, value