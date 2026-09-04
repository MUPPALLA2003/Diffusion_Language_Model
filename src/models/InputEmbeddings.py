import torch
import torch.nn as nn

class Embeddings(nn.Module):

    def __init__(self,vocab_size:int,d_model:int,max_time_steps:int)->None:

        super().__init__()

        self.embedding = nn.Embedding(vocab_size,d_model)
        self.time_embeddings = nn.Embedding(max_time_steps,d_model)

    def forward(self,input_ids:torch.Tensor,time_step:torch.Tensor)->torch.Tensor:

        tok_embed = self.embedding(input_ids)
        time_embed = self.time_embeddings(time_step).unsqueeze(1)

        x = tok_embed + time_embed

        return x  

