import json

import hydra
from hydra.core.hydra_config import HydraConfig

from src.data_utils.corpus import Corpus
from src.data_utils.query import build_queries, sample_queries
from src.evaluation.metrics import Evaluate
from src.retrievers.bm25 import BM25
from src.retrievers.dpr import DPR
from src.retrievers.utils import retrieveQueryAndGetRelevancies


class HybridRetriever:
    def __init__(self, bm25, dpr):
        self.bm25 = bm25
        self.dpr = dpr

    def Lookup(self, queries, k):
        candidate_k = max(100, k)
        bm25_results = self.bm25.Lookup(queries=queries, k=candidate_k)
        dpr_results = self.dpr.Lookup(queries=queries, k=candidate_k)

        results = []
        for bm25_docs, dpr_docs in zip(bm25_results, dpr_results):
            scores = {}
            documents = {}

            for ranking in (bm25_docs, dpr_docs):
                for rank, document in enumerate(ranking, start=1):
                    doc_id = document.GetId()
                    documents[doc_id] = document
                    scores[doc_id] = scores.get(doc_id, 0) + 1 / (60 + rank)

            ranked_ids = sorted(scores, key=scores.get, reverse=True)
            results.append([documents[doc_id] for doc_id in ranked_ids[:k]])

        return results


@hydra.main(config_path="config", config_name="fiqa_experiment.yaml", version_base=None)
def main(cfg):

    corpus = Corpus(dataset_name=cfg.dataset.name,
        base_dir=f"{cfg.base_path}/retrieval_data",
    )


    documents = corpus.all_documents
    bm25 = BM25(documents=documents)
    dpr = DPR(cfg=cfg, documents=documents)
    retriever = HybridRetriever(bm25, dpr)

    train_queries = build_queries(split=corpus.train, corpus=corpus)
    train_queries = sample_queries(train_queries, cfg.dataset.train_eval_sample)
    val_queries = build_queries(split=corpus.val, corpus=corpus)
    test_queries = build_queries(split=corpus.test, corpus=corpus)

    save_dir = HydraConfig.get().runtime.output_dir

    for split, queries in (("train", train_queries),("val", val_queries),("test", test_queries),):


        relevancies = retrieveQueryAndGetRelevancies(retriever, queries, k=cfg.top_k)
        averages, scores = Evaluate(relevancies, queries)
        print(f"{split.capitalize()} results: {averages}")

        if split in ("val", "test"):
            data = {
                "query_ids": [query.id for query in queries],
                "recall": scores["recall"],
                "std_recall": scores["std_recall"],
                "reciprocal_rank": scores["reciprocal_rank"],
                "precision": scores["precision"],
                "relevancies": relevancies,
                "n_relevant": [query.getNumberOfRelevantDocuments() for query in queries],
            }
            with open(f"{save_dir}/{split}_per_query.json", "w", encoding="utf-8") as file:
                json.dump(data, file, indent=2)


if __name__ == "__main__":
    main()