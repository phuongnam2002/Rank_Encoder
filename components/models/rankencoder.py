import torch
import torch.nn as nn
from typing import Optional
from transformers import (
    RobertaPreTrainedModel,
    PretrainedConfig,
    RobertaModel
)

from components.models.module import (
    Pooler,
    SimilarityFunction,
    spearman_correlation
)


class RankEncoder(RobertaPreTrainedModel):
    _keys_to_ignore_on_save = [r"lm_head.decoder.weight", r"lm_head.decoder.bias"]
    _keys_to_ignore_on_load_missing = [
        r"position_ids",
        r"lm_head.decoder.weight",
        r"lm_head.decoder.bias",
    ]

    def __init__(self, config: PretrainedConfig, args):
        super().__init__(config)
        self.args = args
        self.config = config

        self.roberta = RobertaModel(config, add_pooling_layer=False)

        self.pooler = Pooler(self.args.pooler_type)
        self.sim_fn = SimilarityFunction(name_fn=args.sim_fn)

        self.mse = nn.MSELoss(reduction="mean")
        self.ce = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

        self.update_keys_to_ignore(config, ["lm_head.decoder.weight"])

        # Initialize weights and apply final processing
        self.post_init()

    def get_output(
            self,
            input_ids: Optional[torch.LongTensor] = None,
            attention_mask: Optional[torch.FloatTensor] = None,
            **kwargs
    ):
        outputs = self.roberta(input_ids, attention_mask=attention_mask, )
        pooled_output = self.pooler(attention_mask, outputs)

        return pooled_output

    def forward(
            self,
            input_ids: Optional[torch.LongTensor] = None,
            attention_mask: Optional[torch.FloatTensor] = None,
            input_ids_positive: Optional[torch.LongTensor] = None,
            attention_mask_positive: Optional[torch.FloatTensor] = None,
            distances1: Optional[torch.FloatTensor] = None,
            distances2: Optional[torch.FloatTensor] = None,
            **kwargs
    ):
        pooled_output = self.get_output(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        if not kwargs.get("is_train", ""):
            return pooled_output

        pooled_output_positive = self.get_output(
            input_ids=input_ids_positive,
            attention_mask=attention_mask_positive,
        )

        sim_scores = self.sim_fn(pooled_output, pooled_output_positive)

        labels = torch.arange(sim_scores.size(0)).long().to(pooled_output.device)

        spearman_scores = spearman_correlation(distances1, distances2).to(pooled_output.device)

        spearman_scores_bound = torch.logical_and(
            spearman_scores <= self.args.sim_thresh_up,
            spearman_scores >= self.args.sim_thresh_low
        ).float().to(pooled_output.device)  # 1 if satisfy else 0

        loss_ct = self.ce(sim_scores, labels)

        mse_loss = self.mse(sim_scores * self.args.temperature, spearman_scores)

        loss_re = torch.sum(mse_loss * spearman_scores_bound) / torch.sum(spearman_scores_bound)

        if self.args.loss_type == "hinge":
            loss = torch.max(loss_ct, self.args.lambda_train * loss_re)
        elif self.args.loss_type == "weighted_sum":
            loss = loss_ct + self.args.lambda_train * loss_re

        else:
            raise ValueError(
                "Invalid value for loss_type. Supported values are 'hinge' and 'weighted_sum'."
            )

        return loss
