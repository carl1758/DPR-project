import hydra
import json
from src.data_utils.corpus import Corpus
from src.retrievers.tf_idf import TFIDF
from src.retrievers.bm25 import BM25
from src.retrievers.dpr import DPR
from src.data_utils.query import build_queries, sample_queries
from src.retrievers.utils import retrieveQueryAndGetRelevancies
from src.evaluation.metrics import Evaluate
from hydra.core.hydra_config import HydraConfig

def build_per_query(queries, scores, relevancies):
    return {
        "query_ids": [query.id for query in queries],
        "recall": scores["recall"],
        "std_recall": scores["std_recall"],
        "reciprocal_rank": scores["reciprocal_rank"],
        "precision": scores["precision"],
        "relevancies": relevancies,
        "n_relevant": [query.getNumberOfRelevantDocuments() for query in queries],
    }

@hydra.main(config_path='config', config_name='fiqa_experiment.yaml', version_base=None)
def main(cfg):

    corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=f'{cfg.base_path}/retrieval_data')

    train_queries = build_queries(split=corpus.train, corpus=corpus)
    train_queries = sample_queries(train_queries, cfg.dataset.train_eval_sample)
    val_queries =   build_queries(split=corpus.val, corpus=corpus)
    test_queries =  build_queries(split=corpus.test, corpus=corpus)

    if cfg.retriever.method == "tf_idf":
        retriever = TFIDF(documents=corpus.all_documents)
    elif cfg.retriever.method == "bm25":
        retriever = BM25(documents=corpus.all_documents)
    elif cfg.retriever.method == "dpr":
        retriever = DPR(cfg=cfg, documents=corpus.all_documents)
    else: 
        raise ValueError(f"unknown method {cfg.retriever.method}")

    retriever_train_relevancies = retrieveQueryAndGetRelevancies(retriever, train_queries, k=cfg.top_k)
    retriever_val_relevancies = retrieveQueryAndGetRelevancies(retriever, val_queries, k=cfg.top_k)
    retriever_test_relevancies = retrieveQueryAndGetRelevancies(retriever, test_queries, k=cfg.top_k)


    train_scores_avg, _ = Evaluate(retriever_train_relevancies, train_queries)
    val_scores_avg, val_scores = Evaluate(retriever_val_relevancies, val_queries)
    test_scores_avg, test_scores = Evaluate(retriever_test_relevancies, test_queries)

    print(f'Train results: {train_scores_avg}')
    print(f'Val results: {val_scores_avg}')
    print(f'Test results: {test_scores_avg}')

    save_dir = HydraConfig.get().runtime.output_dir
    per_query = {
        "val": build_per_query(val_queries, val_scores, retriever_val_relevancies),
        "test": build_per_query(test_queries, test_scores, retriever_test_relevancies),
    }

    for split, data in per_query.items():
        with open(f"{save_dir}/{split}_per_query.json", "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)


if __name__ == '__main__':
    main()