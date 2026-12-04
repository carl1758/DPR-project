from src.retrievers.models.build import build_encoder
import torch 
from src.retrievers.base_retriever import Retriever
import transformers
from src.retrievers.vector_index import VectorIndex
import os

class DPR(Retriever):
    def __init__(self, cfg, documents: list[dict] = None, index_path: str = None, encoders: tuple = None) -> None:
        super(DPR, self).__init__(documents, index_path)
        self.cfg = cfg
        self.device = self.cfg.get('device', 'cpu')

        if not encoders:
            self.__load_models()
        else:
            self.query_encoder, self.document_encoder = encoders
            self.query_encoder.to(self.device)
            self.document_encoder.to(self.device)


        self.tokenizer = transformers.AutoTokenizer.from_pretrained("bert-base-uncased")
        self.tokenizer_args = {"padding":True, "truncation":True, "return_tensors": "pt", 'max_length': self.cfg.model.max_length}

        texts = [document.GetText() for document in self.index.GetDocuments()] 
        doc_ids = [document.GetId() for document in self.index.GetDocuments()]
        vector_index_path = self.cfg.model.get('vector_index_path')

        if vector_index_path and os.path.exists(vector_index_path):
            self.vector_index = VectorIndex.load(vector_index_path, device=self.device)
            if self.vector_index.doc_ids != doc_ids: 
                raise ValueError("index built for another corpus or order")
        else:
            vectors = self.__encode(texts, self.document_encoder)
            self.vector_index = VectorIndex(vectors, doc_ids)
            if vector_index_path:
                self.vector_index.save(vector_index_path)

    def CalculateScores(self, queries: list[str]):
        query_vectors = self.__encode(queries, self.query_encoder)
        return (query_vectors @ self.vector_index.vectors.T).cpu().numpy()

    def Lookup(self, queries: list[str], k: int) -> list:
        query_vectors = self.__encode(queries, self.query_encoder)                               

        _, indices = self.vector_index.search(query_vectors, k)     

        documents = self.index.GetDocuments()              

        results = []
        for row in indices.tolist():                       
            results.append([documents[i] for i in row])               
        return results


    def __load_models(self):
        self.query_encoder, self.document_encoder = build_encoder(self.cfg.model), build_encoder(self.cfg.model)
        
        query_weights_path = self.cfg.model.get("query_encoder_weights_path")
        if query_weights_path:
            self.query_encoder.load_state_dict(torch.load(query_weights_path, map_location=self.device))

        document_weights_path = self.cfg.model.get("document_encoder_weights_path")
        if document_weights_path:
            self.document_encoder.load_state_dict(torch.load(document_weights_path, map_location=self.device))
        
        self.query_encoder.to(self.device)
        self.document_encoder.to(self.device)

    def __encode(self, texts: list[str], encoder, batch_size: int = 64):
        encoder.eval() 
        batch_vectors = []

        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch_text = texts[start:start + batch_size]
                documents_ = self.tokenizer(batch_text, **self.tokenizer_args)
                documents_ = documents_.to(self.device) 
                document_vectors = encoder(x = documents_['input_ids'], attention_mask = documents_['attention_mask'])
                batch_vectors.append(document_vectors)

        return torch.cat(batch_vectors, dim=0)

        

