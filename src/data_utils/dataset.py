from src.data_utils.document import Document
import random

class DocumentDataset:
    def __init__(self, documents: list[dict]) -> None:
        self.documents: list[Document] = self.__BuildDocuments(documents)
        
    def __BuildDocuments(self, documents):
        seen_ids = set()
        result = []

        for entries in documents:
            for text, _id in zip(entries["text"], entries["document_id"]):
                if _id in seen_ids:
                    continue

                seen_ids.add(_id)
                result.append(Document(text=text, _id=_id))

        return result
        
        
    def GetDocuments(self) -> list[Document]:
        return self.documents

def build_training_pairs(split): 
    questions = []
    documents = []
    for row in split:
        questions.append(row['question'])
        documents.append(random.choice(row['text'])) 
    return questions, documents

        