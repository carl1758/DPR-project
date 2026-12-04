import torch
import torch.nn as nn
from src.training.loss import DPRLoss
from src.data_utils.dataset import build_training_pairs
import transformers
from datasets import Dataset
import os
import math
from typing import Callable

class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.criterion = DPRLoss()

    def train(self, query_encoder: nn.Module, document_encoder: nn.Module, train_split: Dataset, save_dir: str, device: str = "cpu", evaluate_fn: Callable = None):
        query_encoder.to(device)
        document_encoder.to(device)

        optimiser_query = torch.optim.AdamW(query_encoder.parameters(), lr=self.cfg.model.lr)
        optimiser_document = torch.optim.AdamW(document_encoder.parameters(), lr=self.cfg.model.lr)

        tokenizer = transformers.AutoTokenizer.from_pretrained("bert-base-uncased")
        tokenizer_args = {"padding":True, "truncation":True, "return_tensors": "pt", 'max_length': self.cfg.model.max_length}

        steps_per_epoch = math.ceil(len(train_split) / self.cfg.model.batch_size)
        total_steps = steps_per_epoch * self.cfg.model.epochs
        warmup_steps = int(total_steps * self.cfg.model.warmup_ratio)

        scheduler_query = transformers.get_linear_schedule_with_warmup(
                                            optimiser_query,
                                            num_warmup_steps=warmup_steps,
                                            num_training_steps=total_steps,
                                        )
        scheduler_document = transformers.get_linear_schedule_with_warmup(
                                            optimiser_document,
                                            num_warmup_steps=warmup_steps,
                                            num_training_steps=total_steps,
                                        )

        
        best_score = -1 
        epochs_without_improvement = 0

        for epoch in range(self.cfg.model.epochs):
            
            train_loader = torch.utils.data.DataLoader(
                        list(zip(*build_training_pairs(train_split))),
                        batch_size=self.cfg.model.batch_size,
                        shuffle=True,
                    )
            
            cur_loss = 0
            query_encoder.train()
            document_encoder.train()

            for batch_questions, batch_documents in train_loader:
                questions_ = tokenizer(list(batch_questions), **tokenizer_args)
                documents_ = tokenizer(list(batch_documents), **tokenizer_args)

                questions_ = questions_.to(device)
                documents_ = documents_.to(device)
                
                optimiser_query.zero_grad()
                optimiser_document.zero_grad()

                question_vectors = query_encoder(x=questions_['input_ids'], attention_mask = questions_['attention_mask'])
                document_vectors = document_encoder(x = documents_['input_ids'], attention_mask = documents_['attention_mask'])

                batch_loss = self.criterion(question_vectors, document_vectors) 
                batch_loss.backward()

                torch.nn.utils.clip_grad_norm_(query_encoder.parameters(), max_norm=self.cfg.model.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(document_encoder.parameters(), max_norm=self.cfg.model.max_grad_norm)

                optimiser_query.step()
                scheduler_query.step()

                optimiser_document.step()
                scheduler_document.step()

                cur_loss += batch_loss.item()

            print("Epoch %2i : Train Loss %f" % (epoch+1, cur_loss / len(train_loader)))
            if evaluate_fn:
                val_score = evaluate_fn(query_encoder, document_encoder)
                print(f"Val score: {val_score}")
                if val_score > best_score:
                    best_score = val_score
                    epochs_without_improvement = 0
                    os.makedirs(save_dir, exist_ok=True)
                    torch.save(query_encoder.state_dict(), os.path.join(save_dir, "query_encoder.pt"))
                    torch.save(document_encoder.state_dict(), os.path.join(save_dir, "document_encoder.pt"))
                else: 
                    epochs_without_improvement += 1
                    if epochs_without_improvement == self.cfg.model.patience:
                        print(f"Patience ran out, stopping...")
                        break
            else:
                os.makedirs(save_dir, exist_ok=True)
                torch.save(query_encoder.state_dict(), os.path.join(save_dir, "query_encoder.pt"))
                torch.save(document_encoder.state_dict(), os.path.join(save_dir, "document_encoder.pt"))


                
        

