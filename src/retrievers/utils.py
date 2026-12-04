from src.retrievers.base_retriever import Retriever
from src.data_utils.query import Query

def retrieveQueryAndGetRelevancies(
    model: Retriever, queries: list[Query], k: int, batch_size: int = 500
):
    """
    @param model: Retrieval model
    @param queries: A list of queries.
    @param k: Top-k relevant documents to consider.
    @param batch_size: Maximum number of queries per lookup.

    Returns a list of lists of booleans that are True when the retrieved document matches the ground truth of that query.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    relevancies = []
    for start in range(0, len(queries), batch_size):
        batch = queries[start:start + batch_size]
        retrieved_documents = model.Lookup(
            queries=[query.getQuery() for query in batch], k=k
        )
        batch_relevancies = [
            [query.isDocumentRelevant(document) for document in documents]
            for query, documents in zip(batch, retrieved_documents)
        ]
        relevancies.extend(batch_relevancies)

    return relevancies

