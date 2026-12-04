from src.retrievers.models.encoder import TransformerEncoder
from src.retrievers.models.pretrained_encoder import PretrainedEncoder

def build_encoder(model_cfg):
    if model_cfg.type == "pretrained":
        encoder = PretrainedEncoder(model_name=model_cfg.model_name)
    else: 
        # n_heads, n_layers, emb_dim, hidden_dim, feed_forward_dim
        encoder = TransformerEncoder(n_heads = model_cfg.n_heads,
                                        n_layers = model_cfg.n_layers,
                                        emb_dim = model_cfg.emb_dim,
                                        hidden_dim = model_cfg.hidden_dim,
                                        feed_forward_dim = model_cfg.feed_forward_dim,
                                        pooling_type= model_cfg.pooling_type)

    return encoder
    