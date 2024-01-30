import wandb
import torch
import statistics
import numpy as np
from tqdm import tqdm
from typing import Optional
from lion_pytorch import Lion
from tqdm.auto import tqdm, trange
from torch.utils.data import DataLoader
from transformers.optimization import get_scheduler
from transformers.trainer_pt_utils import get_parameter_names
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from utils.metrics import recall
from components.loaders.dataloader import OnlineDataset
from components.loaders.utils import convert_text_to_features
from components.models.module import create_rank_vector, dot_product_scores_numpy

from utils.utils import logger
from utils.io import load_json
from utils.early_stopping import EarlyStopping


class RankerTrainer:
    def __init__(
            self,
            args,
            ranker: Optional[torch.nn.Module],
            dense: Optional[torch.nn.Module],
            train_dataset: Optional[OnlineDataset] = None,
            tokenizer: Optional[PreTrainedTokenizerBase] = None,
    ):
        self.args = args

        self.dense = dense
        self.ranker = ranker
        self.corpus_embeddings = None

        self.tokenizer = tokenizer
        self.train_dataset = train_dataset

    def train(self):
        train_dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.args.train_batch_size,
            drop_last=self.args.dataloader_drop_last,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )

        if self.args.max_steps > 0:
            t_total = self.args.max_steps
            self.args.num_train_epochs = (
                    self.args.max_steps
                    // (len(train_dataloader) // self.args.gradient_accumulation_steps)
                    + 1
            )
        else:
            t_total = (
                    len(train_dataloader)
                    // self.args.gradient_accumulation_steps
                    * self.args.num_train_epochs
            )

        # Prepare optimizer and schedule (linear warmup and decay)
        optimizer = self.get_optimizer()

        scheduler = get_scheduler(
            self.args.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=self.args.warmup_steps,
            num_training_steps=t_total,
        )

        # Train!
        logger.info("***** Running training *****")
        logger.info("  Num examples = %d", len(self.train_dataset))
        logger.info("  Num Epochs = %d", self.args.num_train_epochs)
        logger.info("  Total train batch size = %d", self.args.train_batch_size)
        logger.info(
            "  Gradient Accumulation steps = %d", self.args.gradient_accumulation_steps
        )
        logger.info("  Total optimization steps = %d", t_total)
        logger.info("  Logging steps = %d", self.args.logging_steps)
        logger.info("  Save steps = %d", self.args.save_steps)

        global_step = 0
        tr_loss = 0.0

        self.ranker.zero_grad()

        train_iterator = trange(int(self.args.num_train_epochs), desc="Epoch")
        early_stopping = EarlyStopping(patience=self.args.early_stopping, verbose=True)

        # Automatic Mixed Precision
        scaler = torch.cuda.amp.GradScaler()

        # Load corpus embeddings
        print('Load corpus embeddings')
        self.corpus_embeddings = []
        for id in tqdm(range(len(self.train_dataset))):
            data_point = self.train_dataset[id]
            inputs = {
                "input_ids": data_point[2].unsqueeze(0).to(self.args.device),
                "attention_mask": data_point[3].unsqueeze(0).to(self.args.device)
            }

            with torch.no_grad():
                outputs = self.dense(**inputs)

            self.corpus_embeddings.extend(outputs.tolist())

        self.corpus_embeddings = torch.tensor(self.corpus_embeddings, device=self.args.device)

        for _ in train_iterator:
            epoch_iterator = tqdm(
                train_dataloader, desc="Iteration", position=0, leave=True
            )
            logger.info(f"Epoch {_}")

            for step, batch in enumerate(epoch_iterator):
                self.ranker.train()
                self.dense.eval()
                batch = tuple(t.to(self.args.device) for t in batch)  # GPU or CPU

                inputs = {
                    "input_ids": batch[0],
                    "attention_mask": batch[1],
                    "input_ids_positive": batch[2],
                    "attention_mask_positive": batch[3],
                    "is_train": True
                }

                anchors = {
                    "input_ids": batch[0],
                    "attention_mask": batch[1],
                }

                positives = {
                    "input_ids": batch[2],
                    "attention_mask": batch[3],
                }

                with torch.no_grad():
                    pooled_outputs = self.dense(**anchors)
                    pooled_outputs_positive = self.dense(**positives)

                inputs["distances1"] = create_rank_vector(pooled_outputs, self.corpus_embeddings,
                                                          sim_fn=self.args.sim_fn)
                inputs["distances2"] = create_rank_vector(pooled_outputs_positive, self.corpus_embeddings,
                                                          sim_fn=self.args.sim_fn)

                with torch.cuda.amp.autocast():
                    loss = self.ranker(**inputs)

                wandb.log({"Train Loss": loss.item()})

                if self.args.gradient_accumulation_steps > 1:
                    loss = loss / self.args.gradient_accumulation_steps

                scaler.scale(loss).backward()

                tr_loss += loss.item()
                if (step + 1) % self.args.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.ranker.parameters(), self.args.max_grad_norm
                    )

                    scaler.step(optimizer)
                    scheduler.step()
                    scaler.update()

                    self.ranker.zero_grad()
                    global_step += 1

                if self.args.logging_steps > 0 and global_step % self.args.logging_steps == 0:
                    logger.info(f"Tuning metrics: {self.args.tuning_metric}")
                    results = self.evaluate_on_benchmark(top_k_results=[1, 5])
                    for k, v in results.items():
                        results[k] = statistics.mean(v)

                    wandb.log({"Eval": results})
                    early_stopping(results[self.args.tuning_metric], self.ranker, self.args)
                    if early_stopping.early_stop:
                        logger.info('Early stopping')
                        break

                if 0 < self.args.max_steps < global_step:
                    epoch_iterator.close()
                    break

            if 0 < self.args.max_steps < global_step or early_stopping.early_stop:
                train_iterator.close()
                break
        return

    def evaluate_on_benchmark(self, top_k_results=None):
        """
        Evaluate the performance of the model on a benchmark dataset.
        Args:
            query_and_ground_truth (List[dict]): A list of dictionaries containing query and ground truth pairs.
                Each dictionary has the following keys:
                    - 'query': The query string.
                    - 'gt': The ground truth identifier.
            corpus (List[dict]): A list of dictionaries representing the corpus.
                Each dictionary has the following keys:
                    - 'text': The text content of the document.
                    - 'meta': A dictionary containing metadata information with the following keys:
                        - 'id': The identifier of the document.
                        - 'title': The title of the document.
                        - 'grade': The grade level of the document.
                        - 'unit': The unit of the document.
                        - 'section': The section of the document.
        """

        if top_k_results is None:
            top_k_results = [5, 10, 20]

        results = {}

        self.dense.eval()
        self.ranker.eval()

        for paths in self.args.benchmark_dir:
            (benchmark_path, corpus_path) = paths
            name_benchmark = benchmark_path.split("/")[-1].split(".")[0]
            benchmark = load_json(benchmark_path)
            corpus = load_json(corpus_path)

            embedding_corpus = None
            ids_corpus = []

            for i in range(0, len(corpus), self.args.eval_batch_size):
                batch_input_ids = []
                batch_attention_mask = []

                for doc in corpus[i: i + self.args.eval_batch_size]:
                    ids_corpus.append(doc['meta']['id'])
                    document = doc['text']

                    (
                        input_ids_document,
                        attention_mask_document,
                    ) = convert_text_to_features(
                        text=document,
                        tokenizer=self.tokenizer,
                        max_seq_len=self.args.max_seq_len_document,
                    )
                    batch_input_ids.append(input_ids_document)
                    batch_attention_mask.append(attention_mask_document)

                batch_input_ids = torch.tensor(batch_input_ids, dtype=torch.long).to(
                    self.args.device
                )
                batch_attention_mask = torch.tensor(batch_attention_mask, dtype=torch.long).to(
                    self.args.device
                )

                with torch.no_grad():
                    inputs = {
                        "input_ids": batch_input_ids,
                        "attention_mask": batch_attention_mask,
                    }

                    embedding = self.ranker(**inputs)

                if embedding_corpus is None:
                    embedding_corpus = embedding.detach().cpu().numpy()
                else:
                    embedding_corpus = np.append(
                        embedding_corpus, embedding.detach().cpu().numpy(), axis=0
                    )

            embedding_query = None
            ground_truths = []

            for i in range(0, len(benchmark), self.args.eval_batch_size):
                batch_input_ids = []
                batch_attention_mask = []

                for query in benchmark[i: i + self.args.eval_batch_size]:
                    ground_truths.append(query["gt"])
                    query = query["query"]
                    (
                        input_ids_document,
                        attention_mask_document,
                    ) = convert_text_to_features(
                        text=query,
                        tokenizer=self.tokenizer,
                        max_seq_len=self.args.max_seq_len_query,
                    )
                    batch_input_ids.append(input_ids_document)
                    batch_attention_mask.append(attention_mask_document)

                batch_input_ids = torch.tensor(batch_input_ids, dtype=torch.long).to(
                    self.args.device
                )
                batch_attention_mask = torch.tensor(batch_attention_mask, dtype=torch.long).to(
                    self.args.device
                )

                with torch.no_grad():
                    inputs = {
                        "input_ids": batch_input_ids,
                        "attention_mask": batch_attention_mask,
                    }

                    embedding = self.ranker(**inputs)

                if embedding_query is None:
                    embedding_query = embedding.detach().cpu().numpy()
                else:
                    embedding_query = np.append(
                        embedding_query, embedding.detach().cpu().numpy(), axis=0
                    )

            scores = dot_product_scores_numpy(embedding_query, embedding_corpus)

            for score, ground_truth in zip(scores, ground_truths):
                for k in top_k_results:
                    if f"recall_{name_benchmark}_{k}" not in results:
                        results[f"recall_{name_benchmark}_{k}"] = []

                    ind = np.argsort(score)[-k:][::-1]
                    pred = list(map(ids_corpus.__getitem__, ind))

                    results[f"recall_{name_benchmark}_{k}"].append(recall(pred, ground_truth))
        return results

    def get_optimizer(self):
        decay_parameters = get_parameter_names(self.ranker, [torch.nn.LayerNorm])
        decay_parameters = [name for name in decay_parameters if "bias" not in name]
        optimizer_grouped_parameters = [
            {
                "params": [
                    p for n, p in self.ranker.named_parameters() if n in decay_parameters
                ],
                "weight_decay": self.args.weight_decay,
            },
            {
                "params": [
                    p
                    for n, p in self.ranker.named_parameters()
                    if n not in decay_parameters
                ],
                "weight_decay": 0.0,
            },
        ]
        optimizer = Lion(
            optimizer_grouped_parameters,
            lr=self.args.learning_rate
        )
        return optimizer
