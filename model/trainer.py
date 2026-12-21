import torch.nn as nn
import torch.nn.functional as F
from transformers import Trainer

from model.crf import GrammarCRFLoss

## ce_ctc: framewise cross-entropy + 0.05 * CTC, 5 classes (4 labels + CTC blank);
##         the loss used for the published models
## ce_crf: framewise cross-entropy + crf_weight * grammar CRF, 4 classes
LOSS_TYPES = ["ce_ctc", "ce_crf"]
DEFAULT_LOSS = "ce_crf"
DEFAULT_CRF_WEIGHT = 1.0
NUM_LABELS = {"ce_ctc": 5, "ce_crf": 4}


def loss_for_config(config):
    loss_type = getattr(config, "loss_type", None)
    if loss_type in LOSS_TYPES:
        return loss_type
    for loss, num_labels in NUM_LABELS.items():
        if config.num_labels == num_labels:
            return loss
    raise ValueError(f"Cannot tell which loss a model with {config.num_labels} output classes was trained with; "
                     f"choose one with --loss")


class Wav2VOTTrainer(Trainer):
    def __init__(self, *args, loss_type = DEFAULT_LOSS, crf_weight = DEFAULT_CRF_WEIGHT, **kwargs):
        super().__init__(*args, **kwargs)
        if loss_type not in LOSS_TYPES:
            raise ValueError(f"Unknown loss {loss_type!r}; choose from {LOSS_TYPES}")
        self.loss_type = loss_type
        self.crf_weight = crf_weight
        self.crf_loss = GrammarCRFLoss() if loss_type == "ce_crf" else None

    def compute_loss(self, model, inputs, return_outputs = False, num_items_in_batch = None):
        if self.loss_type == "ce_crf":
            return self.compute_ce_crf_loss(model, inputs, return_outputs)

        ## ce_ctc (unchanged)
        ## run model inference
        outputs = model(**inputs)

        ## extract model predictions
        logits = outputs["logits"]
        logits_lengths = outputs['logit_lengths']
        log_probs = F.log_softmax(logits, dim=-1)

        ## reference information
        labels = inputs["labels"]
        sequence_targets = inputs["seq_targets"]
        target_lengths = inputs["target_lengths"]

        loss = None
        if labels is not None:
            ## Interpolate labels to match frames
            labels = labels.unsqueeze(1).float()
            labels = F.interpolate(labels, size=logits.shape[1], mode="nearest")
            labels = labels.squeeze(1).long()

            ## calculate losses
            loss_fct = nn.CrossEntropyLoss(ignore_index = -100, label_smoothing = 0.1)
            framewise_loss = loss_fct(logits.view(-1, logits.shape[-1]), labels.view(-1))

            ## get CTC loss
            if sequence_targets is not None:
                log_probs_ctc = log_probs.permute(1, 0, 2)
                ctc_loss_fn = nn.CTCLoss(blank=4, zero_infinity=True)
                ctc_loss = ctc_loss_fn(
                    log_probs_ctc,
                    sequence_targets,
                    logits_lengths,
                    target_lengths
                )

                ## scale CTC loss down
                alpha = 0.05
                loss = framewise_loss + ctc_loss * alpha
            else:
                loss = framewise_loss

        ## return losses for logging
        self.log({
            "alpha": alpha,
            "framewise_loss": framewise_loss.item(),
            "ctc_loss": ctc_loss.item(),
        })

        if return_outputs:
            ## the frame labels the loss used, for the decoded-boundary eval metrics
            if labels is not None:
                outputs["frame_labels"] = labels
            return loss, outputs
        else:
            return loss

    def compute_ce_crf_loss(self, model, inputs, return_outputs = False):
        ## run model inference
        outputs = model(**inputs)
        logits = outputs["logits"]

        ## Interpolate labels to match frames (as for ce_ctc)
        labels = inputs["labels"].unsqueeze(1).float()
        labels = F.interpolate(labels, size = logits.shape[1], mode = "nearest")
        labels = labels.squeeze(1).long()

        ## framewise loss (as for ce_ctc)
        loss_fct = nn.CrossEntropyLoss(ignore_index = -100, label_smoothing = 0.1)
        framewise_loss = loss_fct(logits.view(-1, logits.shape[-1]), labels.view(-1))

        ## grammar CRF loss on the raw logits
        self.crf_loss.to(logits.device)
        crf_loss, n_used = self.crf_loss(logits, labels)
        loss = framewise_loss + self.crf_weight * crf_loss

        ## return losses for logging
        self.log({
            "crf_weight": self.crf_weight,
            "framewise_loss": framewise_loss.item(),
            "crf_loss": crf_loss.item(),
            ## share of tokens whose gold labelling fits the grammar
            "crf_tokens_used": n_used / logits.shape[0],
        })

        if return_outputs:
            ## the frame labels the loss used, for the decoded-boundary eval metrics
            outputs["frame_labels"] = labels
            return loss, outputs
        else:
            return loss
