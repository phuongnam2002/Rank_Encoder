import os
import torch
import random
import logging
import numpy as np
from transformers import (
    set_seed,
    AutoTokenizer,
    RobertaConfig
)

from components.models.simcse import DenseBiEncoder
from components.models.rankencoder import RankEncoder

MODEL_CLASSES = {
    "unsim-cse-vietnamese-ranker": (RobertaConfig, RankEncoder, AutoTokenizer),
    "supsim-cse-vietnamese-ranker": (RobertaConfig, RankEncoder, AutoTokenizer),
    "unsim-cse-vietnamese-dense": (RobertaConfig, DenseBiEncoder, AutoTokenizer),
}

MODEL_PATH_MAP = {
    "unsim-cse-vietnamese-ranker": "VoVanPhuc/unsup-SimCSE-VietNamese-phobert-base",
    "supsim-cse-vietnamese-ranker": "VoVanPhuc/sup-SimCSE-VietNamese-phobert-base",
    "unsim-cse-vietnamese-dense": "VoVanPhuc/unsup-SimCSE-VietNamese-phobert-base",
}


def _setup_logger():
    log_format = logging.Formatter("[%(asctime)s %(levelname)s] %(message)s")
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(log_format)

    data_dir = './logs/'
    os.makedirs(data_dir, exist_ok=True)
    file_handler = logging.FileHandler('{}/log.txt'.format(data_dir))
    file_handler.setFormatter(log_format)

    logger.handlers = [console_handler, file_handler]

    return logger


logger = _setup_logger()


def set_random_seed(seed):
    if seed is not None:
        set_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def load_tokenizer(args):
    return MODEL_CLASSES[args.ranker_model_type][2].from_pretrained(
        args.model_name_or_path,
        use_fast=args.use_fast_tokenizer
    )
