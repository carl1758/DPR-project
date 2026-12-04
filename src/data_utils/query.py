from src.data_utils.document import Document
import random


class Query:
    def __init__(self, text: str, id: str, relevant_document_ids: list[str], label: str = None) -> None:
        self.text = text
        self.id = id
        self.relevant_document_ids = relevant_document_ids
        self.label = label
        
    def getQuery(self):
        return self.text
    
    def getNumberOfRelevantDocuments(self):
        return len(self.relevant_document_ids)
    
    def isDocumentRelevant(self, document: Document):
        return document.GetId() in self.relevant_document_ids

def build_queries(split, corpus):
    queries = [Query(split['question'][idx], 
                        id=split['query_id'][idx], 
                        relevant_document_ids=corpus.relevant_ids[split['query_id'][idx]]) 
                        for idx in range(split.num_rows)]
        
    return queries

def sample_queries(queries, n, seed=0):
    if n is None or n >= len(queries):
        return queries

    return random.Random(seed).sample(queries, n)
    