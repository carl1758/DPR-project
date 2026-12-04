from src.retrievers.models.pretrained_encoder import PretrainedEncoder
from src.retrievers.models.encoder import TransformerEncoder
import torch
import matplotlib.pyplot as plt  
import os
from src.data_utils.corpus import Corpus
import transformers

MODEL = "frozen_bert"
SCRATCH_TE = "outputs/fiqa/dpr_scratch/2026-11-24_16-04-11/query_encoder.pt"
BERT_FT = "outputs/fiqa/dpr_bert/2026-11-24_08-27-16/query_encoder.pt"
query_id = 'q5500'
output_path = "outputs/figures/attention"
vmax = 0.5

def get_attentions(encoder, input_ids, attention_mask):
    encoder.eval()
    with torch.no_grad(): 
        if isinstance(encoder, PretrainedEncoder):
            encoder.bert.set_attn_implementation('eager')
            result = encoder.bert(input_ids=input_ids, attention_mask=attention_mask, output_attentions=True)
            return list(result.attentions)
        else: 
            r = encoder(x=input_ids, attention_mask=attention_mask)
            return encoder.last_attentions

def plot_attention(matrix, tokens, ax, title, vmax):
    data = matrix.cpu().numpy()       

    image = ax.imshow(data, cmap="viridis", vmin = 0, vmax=vmax)  

    positions = range(len(tokens))     
    ax.set_xticks(positions)
    ax.set_xticklabels(tokens, rotation=90)  
    ax.set_yticks(positions)                 
    ax.set_yticklabels(tokens)             

    ax.set_xlabel("attended token (to)")
    ax.set_ylabel("attending token (from)")                  
    ax.set_title(title)

    plt.colorbar(image, ax=ax, extend='max')         


if MODEL == "scratch":
    encoder = TransformerEncoder(n_layers=6, n_heads=4, emb_dim=128, hidden_dim=32,
                             feed_forward_dim=768, pooling_type="mean")
    encoder.load_state_dict(torch.load(SCRATCH_TE, map_location='cpu'))
    title = "Scratch"
elif MODEL == "frozen_bert":
    encoder = PretrainedEncoder()
    title = "Frozen BERT"
elif MODEL == "finetuned_bert":
    encoder = PretrainedEncoder()
    encoder.load_state_dict(torch.load(BERT_FT, map_location="cpu"))
    title = "Fine-tuned BERT"

corpus = Corpus(dataset_name="fiqa", base_dir="./retrieval_data")

index = corpus.val['query_id'].index(query_id)
question = corpus.val[index]['question']

tokenizer = transformers.AutoTokenizer.from_pretrained("bert-base-uncased")
batch = tokenizer([question], return_tensors='pt')
batch_tokens = tokenizer.convert_ids_to_tokens(batch['input_ids'][0].tolist())


att = get_attentions(encoder, batch["input_ids"], batch["attention_mask"])[-1][0]
avg_att = att.mean(dim=0)

fig, ax = plt.subplots(figsize=(6,5))
plot_attention(avg_att, batch_tokens, ax, title, vmax)
fig.tight_layout()
fig.savefig(f"{output_path}_{MODEL}.png", dpi=150)

