from scipy.sparse import lil_matrix
from src.retrievers.tf_idf import TFIDF
from src.data_utils.document import Document

class BM25(TFIDF):
    def __init__(self, documents: list[dict] = None, index_path: str = None, k1: float = 1.5, b: float = 0.75) -> None:
        super(BM25, self).__init__(documents, index_path)
        self.k1 = k1
        self.b = b
        self.term_to_index = {term: idx for idx, term in enumerate(self.corpus_vocabulary)}
        self.bm25_matrix = self.GetDocumentsBM25Vectors()

    def GetDocumentLengths(self):
        document_lengths = {}
        average_document_length = 0
        for document in self.index.GetDocuments():
            length = len(self.PreprocessText(document.GetText()))
            document_lengths[document] = length
            average_document_length += length
        return document_lengths, average_document_length/len(self.index.GetDocuments())

    def GetBM25Score(self, term, count, document_length, average_document_length):
        #BM score of one term in one document
        length_normalizer = 1 - self.b + self.b * (document_length/average_document_length)
        tf_part = ((count * (self.k1 + 1)) / (count + self.k1 * length_normalizer))
        return self.idf[term] * tf_part
    
    def GetDocumentsBM25Vectors(self):
        """
        Returns a n_documents x n_terms matrix whose element (i, j) is the BM25 score of the j'th term in the i'th document.
        """
        documents = self.index.GetDocuments()
        n_documents = len(documents)
        n_terms = len(self.corpus_vocabulary)
        bm25_matrix = lil_matrix((n_documents, n_terms), dtype=float)
 
        document_lengths, average_document_length = self.GetDocumentLengths()
 
        for i, document in enumerate(documents):
            term_counts = self.GetDocumentTermCounts(document)
            document_length = document_lengths[document]
 
            for term, count in term_counts.items():
                j = self.term_to_index[term]
                bm25_matrix[i, j] = self.GetBM25Score(term, count, document_length, average_document_length)
 
        return bm25_matrix.tocsr()

    
    def CalculateScores(self, queries: list[str]):
        """Calculate scores for a query
        
        Args:
            query (str): The query to calculate scores for
        
        Returns:
            np.array: An array of scores for each document
        """
        query_vector = self.QueryToVector(queries)
        scores = query_vector.dot(self.bm25_matrix.T).toarray()
        return scores