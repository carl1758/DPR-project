import torch
import torch.nn as nn
import transformers

class PretrainedEncoder(nn.Module):
     
    def __init__(self, model_name = "bert-base-uncased"):
        super().__init__()
        self.bert = transformers.AutoModel.from_pretrained(model_name)


    def forward(self, x, attention_mask = None):
        outputs = self.bert(input_ids=x, attention_mask=attention_mask)
        return outputs.last_hidden_state[:,0,:]