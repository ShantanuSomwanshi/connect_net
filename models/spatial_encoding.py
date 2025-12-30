import torch
import torch.nn as nn

class SpatialPositionalEncoding2D(nn.Module):
    def __init__(self, d_model, rows=6, cols=7):
        super().__init__()
        # Create separate embeddings for row and column indices
        self.row_embed = nn.Embedding(rows, d_model)
        self.col_embed = nn.Embedding(cols, d_model)
        
        # Pre-calculate the grid coordinates for all 42 positions
        # row_indices: [0,0,0,0,0,0,0, 1,1,1,1,1,1,1, ...]
        # col_indices: [0,1,2,3,4,5,6, 0,1,2,3,4,5,6, ...]
        self.register_buffer("row_indices", torch.arange(rows).repeat_interleave(cols))
        self.register_buffer("col_indices", torch.arange(cols).repeat(rows))

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, 42, d_model)
        Returns:
            Tensor with spatial information added
        """
        # Retrieve the specific embedding for each coordinate in our 42-token sequence
        rows_p = self.row_embed(self.row_indices)
        cols_p = self.col_embed(self.col_indices)
        
        # Combine row and column information and add to the board data
        pos_encoding = rows_p + cols_p
        return x + pos_encoding.unsqueeze(0)