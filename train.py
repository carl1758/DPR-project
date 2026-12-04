import hydra
from hydra.core.hydra_config import HydraConfig
from src.data_utils.corpus import Corpus
from src.retrievers.models.build import build_encoder
from src.training.trainer import Trainer
from src.data_utils.query import Query, build_queries, sample_queries
from src.evaluation.metrics import Evaluate
from src.retrievers.dpr import DPR
from src.retrievers.utils import retrieveQueryAndGetRelevancies



@hydra.main(config_path='config', config_name='fiqa_experiment.yaml', version_base=None)
def train(cfg):
    corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=f'{cfg.base_path}/retrieval_data')
    
    query_encoder = build_encoder(cfg.model)
    document_encoder = build_encoder(cfg.model)
    save_dir = HydraConfig.get().runtime.output_dir
    train_queries = build_queries(split=corpus.train, corpus=corpus)
    train_queries = sample_queries(train_queries, cfg.dataset.train_eval_sample)
    val_queries = build_queries(split=corpus.val, corpus=corpus)

    def evaluate_val(query_encoder, document_encoder):
        retriever = DPR(cfg=cfg, documents=corpus.all_documents, encoders=(query_encoder, document_encoder))
        retriever_val_relevancies = retrieveQueryAndGetRelevancies(retriever, val_queries, k=cfg.top_k)
        val_scores, _ = Evaluate(retriever_val_relevancies, val_queries)
        return val_scores['recall']


    Trainer(cfg).train(
        query_encoder=query_encoder,
        document_encoder=document_encoder,
        train_split=corpus.train,
        save_dir=save_dir,
        device=cfg.device,
        evaluate_fn=evaluate_val
    )

    cfg.model.query_encoder_weights_path = f"{save_dir}/query_encoder.pt"
    cfg.model.document_encoder_weights_path = f"{save_dir}/document_encoder.pt"

    retriever = DPR(cfg=cfg, documents=corpus.all_documents)
    retriever_train_relevancies = retrieveQueryAndGetRelevancies(retriever, train_queries, k=cfg.top_k)
    retriever_val_relevancies = retrieveQueryAndGetRelevancies(retriever, val_queries, k=cfg.top_k)

    train_scores_avg, _ = Evaluate(retriever_train_relevancies, train_queries)
    val_scores_avg, _ = Evaluate(retriever_val_relevancies, val_queries)


    print(f'Train results: {train_scores_avg}')
    print(f'Val results: {val_scores_avg}')


if __name__ == '__main__':
    train()