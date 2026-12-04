import torch
import os

class VectorIndex:
    def __init__(self, vectors: torch.Tensor, doc_ids: list[str]):
        self.vectors = vectors
        self.doc_ids = doc_ids

    @classmethod
    def load(cls, path, device="cpu"):
        data = torch.load(path, map_location=device)
        return cls(data["vectors"], data["doc_ids"])
    
    def save(self, path):
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        data = {"vectors": self.vectors.cpu(),
            "doc_ids": self.doc_ids,}
        torch.save(data, path)

    def search(self, query_vectors, k):
        query_vectors = query_vectors.to(self.vectors.device)
        scores = query_vectors @ self.vectors.T 
        values, indices = torch.topk(input=scores, k=(min(len(self.doc_ids), k)), dim=1)
        return values, indices 

if __name__ == "__main__":
    vectors = torch.tensor([[1.0, 0.0],
                        [0.0, 1.0],
                        [0.7, 0.7]])
    index = VectorIndex(vectors, ["d0", "d1", "d2"])
    values, indices = index.search(torch.tensor([[1.0, 0.0], [0.0, 2.0]]), k=2)
    print(values, indices)
