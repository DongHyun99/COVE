"""COVE: frozen experts -> alignment -> Synergy Composers -> Task-Conditioned Router -> decoders."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt

from cove import cca
from cove.config import COVEConfig
from cove.losses import multitask_loss, pixel_loss
from cove.model.aligner import ExpertAligner
from cove.model.composer import SynergyComposer
from cove.model.decoder import TaskDecoder
from cove.model.query import TaskQueryEncoder
from cove.model.router import TaskConditionedRouter


class COVE(nn.Module):
    """Trainable part of COVE (the frozen experts run outside, see ``cove.experts``).

    forward(image, expert_features, instructions, labels=None, noise_sigma=0.0, compute_cf=False)

    * image: (B, 3, H, W) RGB in [0, 1]
    * expert_features: {expert: {block: (B, N, D_expert)}} from ``FrozenExperts``
    * instructions: (T, instruction_dim) cached sentence embeddings in task order
    * noise_sigma: Gaussian routing-logit noise scale (training only)
    * compute_cf: add lambda_cf * L_cf to the loss at this step
    """

    def __init__(self, config: COVEConfig):
        super().__init__()
        self.config = config
        self.task_names = list(config.tasks)
        self.expert_names = sorted(config.experts)
        self.aligner = ExpertAligner(config)
        self.composer = SynergyComposer(config, self.expert_names) if config.use_composer else None
        self.candidate_names = self.expert_names + (self.composer.pair_names if self.composer else [])
        self.query_encoder = TaskQueryEncoder(config)
        self.router = TaskConditionedRouter(config)
        self.decoders = nn.ModuleDict({t: TaskDecoder(config, t) for t in self.task_names})

    # ---- candidate pool and routing ----------------------------------------

    def candidates(self, expert_features):
        """Candidate pool {Z_k}: final-block expert features, then pairwise composites."""
        aligned = self.aligner({n: expert_features[n] for n in self.expert_names})
        raw = torch.stack([aligned[n][12] for n in self.expert_names], dim=1)
        if self.composer is None:
            return raw
        return torch.cat((raw, self.composer(aligned)), dim=1)

    def decode(self, queries, weights, values):
        """Orchestrate (Eq. 7) and decode every task. weights: (B, T, H, N, K)."""
        use_ckpt = self.config.grad_checkpointing and self.training and torch.is_grad_enabled()
        predictions = {}
        for t, task in enumerate(self.task_names):
            def run(q, w, v, task=task):
                return self.decoders[task](self.router.fuse(q, w, v))
            args = (queries[:, t], weights[:, t], values[t])
            predictions[task] = ckpt.checkpoint(run, *args, use_reentrant=False) if use_ckpt else run(*args)
        return predictions

    def forward(self, image, expert_features, instructions, labels=None, noise_sigma: float = 0.0,
                compute_cf: bool = False):
        candidates = self.candidates(expert_features)
        queries = self.query_encoder(image, instructions)
        logits, values = self.router.scores(queries, candidates, len(self.expert_names))
        noisy = logits
        if self.training and noise_sigma > 0:
            noisy = logits + noise_sigma * torch.randn_like(logits)                 # Eq. (8)
        weights = noisy.softmax(dim=-1)                                              # q~ (q at eval)
        predictions = self.decode(queries, weights, values)
        out = {"predictions": predictions, "routing_weights": weights, "candidate_names": self.candidate_names}
        if labels is None:
            return out
        loss, task_losses = multitask_loss(predictions, labels, self.config)
        out["task_losses"] = task_losses
        if compute_cf and self.config.cf_weight > 0:
            cf_loss, cf_stats = self.counterfactual_loss(queries, logits, values, weights, labels)
            loss = loss + self.config.cf_weight * cf_loss                            # Eq. (13)
            out["cf_loss"] = cf_loss.detach()
            out.update(cf_stats)
        out["loss"] = loss
        return out

    # ---- Counterfactual Credit Assignment ----------------------------------

    def counterfactual_loss(self, queries, logits, values, weights, labels):
        """L_cf (Eq. 12) from deterministic leave-one-out loss gaps (Eqs. 9-11).

        The model has no dropout/DropPath and the frozen experts, alignment, composers, and
        router are deterministic, so the deterministic measurement pass of Algorithm 1
        reduces to the cached candidate values and the noise-free logits of the training
        forward: q = softmax(z). Only the orchestration output block, decoder, and head are
        re-run, once for the reference q and once per masked candidate.
        """
        tasks = [t for t in self.task_names if t in labels]
        grid, K = self.config.token_grid, len(self.candidate_names)
        with torch.no_grad():
            q = logits.detach().softmax(dim=-1)
            cached_q, cached_v = queries.detach(), [v.detach() for v in values]
            reference, valid = {}, {}
            preds = self.decode(cached_q, q, cached_v)
            for t in tasks:
                loss_map, pix_valid = pixel_loss(t, preds[t], labels[t], self.config)
                reference[t], valid[t] = cca.pool_to_tokens(loss_map, pix_valid, grid)
            gaps = {t: [] for t in tasks}
            for k in range(K):
                preds = self.decode(cached_q, cca.leave_one_out(q, k), cached_v)
                for t in tasks:
                    loss_map, pix_valid = pixel_loss(t, preds[t], labels[t], self.config)
                    gaps[t].append(cca.pool_to_tokens(loss_map, pix_valid, grid)[0] - reference[t])   # Eq. (10)
            gaps = {t: torch.stack(g, dim=-1) for t, g in gaps.items()}                  # (B, N, K)
            targets = {t: cca.counterfactual_target(g, self.config.cf_kappa) for t, g in gaps.items()}
        # Routing distribution of the training forward, averaged over routing heads.
        q_tilde = weights.mean(dim=2)                                                     # (B, T, N, K)
        index = {t: i for i, t in enumerate(self.task_names)}
        per_task = [cca.counterfactual_loss(q_tilde[:, index[t]], targets[t], valid[t]) for t in tasks]
        cf_loss = torch.stack(per_task).mean()                                           # 1/|T| sum_t
        stats = {
            "cf_gap_mean": torch.stack([gaps[t].mean(dim=(0, 1)) for t in tasks]).mean(0),
            "cf_target_mean": torch.stack([targets[t].mean(dim=(0, 1)) for t in tasks]).mean(0),
        }
        return cf_loss, stats
