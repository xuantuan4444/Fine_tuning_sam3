"""FtTrainer = the official sam3.train.trainer.Trainer with run_val replaced, a fix of one repo kernel, and a
non-finite guard.

Training (epoch loop, forward, losses, matcher, AdamW, bf16 AMP, gradient clipping, lr schedule, saving /
loading the resume checkpoint) is the repo code, untouched, except:

Focal-loss backward fix (28/11, FOCAL_BWD_FIX; found by ft_diag_nan.py): the backward of the repo's Triton
sigmoid focal loss (sam3/train/loss/sigmoid_focal_loss.py, _inner_focal_loss_bwd) computes the modulating factor
as pow(1 - p_t, gamma - 1) * (1 - p_t). The presence loss uses gamma = 0, so when the sigmoid saturates
(confident and correct presence logit, |x| > ~17: 1 - p_t == 0 in fp32) it is inf * 0 = NaN, while the forward
(pow(0, 0) = 1) stays finite. VOC A2 hit this on 139 of its first 200 steps; the repo GradScaler skipped those
steps and halved its scale each time until it was 0, then 0 * inf = NaN reached the weights. The fix keeps the
kernel and only replaces the NON-FINITE entries of its gradient with the analytic gradient (same formula,
computed in PyTorch; where 1 - p_t == 0 the gamma-term is 0). Finite entries are bit-identical, so a run that
never hit the bug (City A2) is unchanged.

Non-finite guard (28/11, _step / _run_step wrap the repo methods): a step whose matching cost, loss or gradients
are non-finite is logged to <ds>_<cfg>_skipped_steps.json (the repo GradScaler skips its optimizer step); the
run stops with an error if the trainable weights are non-finite, after SKIP_MAX_CONSECUTIVE such steps in a row,
or after more than SKIP_MAX_TOTAL. With the focal fix none is expected; every count is reported. The Trainer
calls run_val after every epoch
(val_epoch_freq 1, skip_first_val False; the last epoch's val runs after the loop). Ours:
  1. evaluates the model being trained on the HOLDOUT images with the val inference of ft_eval.py
     (mIoU at every tau of the grid; epoch score = mIoU at the tau chosen by the tau* rule);
  2. if the score is the best so far: overwrites <ds>_<cfg>_best.pt (trained weights only),
     <ds>_<cfg>_best.json and <ds>_<cfg>_holdout_conf_tau.npz;
  3. appends the epoch to <ds>_<cfg>_holdout_history.json (also used to skip epochs already evaluated
     when a killed job is resumed);
  4. early stopping: after PATIENCE epochs without a gain > MIN_GAIN it sets max_epochs = epoch + 1,
     so the repo's own loop ends. The lr at step s depends only on s (apart from the 20 cooldown steps
     before the cap), so stopping at epoch e gives the same model as training to the cap and taking e.
"""
from __future__ import annotations

import gc
import logging
import math
import time

import os

import numpy as np
import sam3.train.trainer as repo_trainer
import torch
from sam3.train.trainer import Trainer, unwrap_ddp_if_wrapped

import ft_common as fc
import ft_eval
import ft_model

# The repo's Trainer.__init__ logs EVERY environment variable (train_utils.log_env_variables) into
# train_log/log.txt and stdout, i.e. into the logs we pack and send back. The server environment may hold
# tokens / passwords, so only the variables useful for debugging a run are logged.
_ENV_PREFIXES = ("CUDA", "NVIDIA", "TORCH", "NCCL", "PYTORCH", "SLURM_JOB", "SLURM_GPUS", "SLURM_CPUS", "OMP_",
                 "MKL_", "HYDRA", "MASTER_ADDR", "MASTER_PORT", "RANK", "LOCAL_RANK", "WORLD_SIZE", "HOSTNAME")
_ENV_SECRET = ("KEY", "TOKEN", "SECRET", "PASS", "CREDENTIAL", "AUTH")


def _log_env_variables_filtered():
    keep = sorted(k for k in os.environ if k.startswith(_ENV_PREFIXES) and not any(s in k.upper() for s in _ENV_SECRET))
    logging.info("Logging ENV_VARIABLES (filtered by ft_trainer: %d of %d shown)", len(keep), len(os.environ))
    logging.info("".join(f"{k}={os.environ[k]}\n" for k in keep))


repo_trainer.log_env_variables = _log_env_variables_filtered


# ----------------------------------------------------------------------------------------------
# Focal-loss backward fix (see the module docstring)
# ----------------------------------------------------------------------------------------------
FOCAL_FIXED = {"calls_with_fix": 0, "elements_fixed": 0}


def focal_grad(inputs, targets, alpha, gamma, grad_output):
    """Analytic d(loss)/d(inputs) of the sigmoid focal loss of sam3/train/loss/sigmoid_focal_loss.py
    (same formula as its _inner_focal_loss_bwd, fp32), without the 0 * inf of the saturated case."""
    x, y = inputs.float(), targets.float()
    sig = torch.sigmoid(x)
    p_t = sig * y + (1 - sig) * (1 - y)
    one_m = 1 - p_t
    alpha_t = alpha * y + (1 - alpha) * (1 - y)
    bce = x.clamp(min=0) - x * y + torch.log(1 + torch.exp(-x.abs()))
    mod = one_m.pow(gamma)                                   # pow(0, 0) = 1, as the forward kernel
    d_pt = (2 * y - 1) * sig * (1 - sig)
    pos = one_m > 0
    d_mod = torch.where(pos, -gamma * d_pt * one_m.clamp(min=1e-30).pow(gamma - 1), torch.zeros_like(x))
    g = grad_output.float()
    g = g.reshape(()) if g.numel() == 1 else g.reshape(x.shape)
    return g * alpha_t * ((sig - y) * mod + d_mod * bce)


def _safe_focal_backward(orig):
    def backward(ctx, grad_output):
        grads = orig(ctx, grad_output)
        gi = grads[0]
        bad = ~torch.isfinite(gi)
        if bool(bad.any()):
            inputs, targets = ctx.saved_tensors
            ref = focal_grad(inputs, targets, ctx.alpha, ctx.gamma, grad_output).to(gi.dtype)
            FOCAL_FIXED["calls_with_fix"] += 1
            FOCAL_FIXED["elements_fixed"] += int(bad.sum())
            gi = torch.where(bad, ref, gi)
        return (gi,) + tuple(grads[1:])
    return backward


def patch_focal_backward(module):
    for cls in (module.SigmoidFocalLoss, module.SigmoidFocalLossReduced):
        if not getattr(cls, "_ft_focal_fix", False):
            cls.backward = staticmethod(_safe_focal_backward(cls.backward))
            cls._ft_focal_fix = True


import sam3.train.loss.sigmoid_focal_loss as repo_focal     # noqa: E402  (needs triton: server only)

patch_focal_backward(repo_focal)


def focal_selftest(device):
    """On the GPU: the patched Triton backward is finite and equals the analytic gradient, also at saturated
    logits where the unpatched kernel gives NaN (gamma 0, the presence loss) -> report dict; raises if wrong."""
    x0 = torch.tensor([-40.0, -20.0, -5.0, -0.5, 0.0, 0.7, 5.0, 20.0, 40.0], device=device)
    y = torch.tensor([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], device=device)
    rep = {}
    for alpha, gamma in [(0.5, 0.0), (0.25, 2.0)]:
        for name, fn in [("reduce", repo_focal.triton_sigmoid_focal_loss_reduce),
                         ("plain", lambda a, b, c, d: repo_focal.triton_sigmoid_focal_loss(a, b, c, d).sum())]:
            x = x0.clone().requires_grad_(True)
            before = FOCAL_FIXED["elements_fixed"]
            fn(x, y, alpha, gamma).backward()
            ref = focal_grad(x0, y, alpha, gamma, torch.ones((), device=device))
            ok = bool(torch.isfinite(x.grad).all()) and bool(torch.allclose(x.grad, ref, rtol=1e-4, atol=1e-7))
            rep[f"{name}_alpha{alpha}_gamma{gamma}"] = {"ok": ok, "fixed": FOCAL_FIXED["elements_fixed"] - before}
            if not ok:
                raise fc.PipelineError(f"focal backward fix self-test failed ({name}, gamma {gamma}): "
                                       f"{x.grad.tolist()} vs {ref.tolist()}")
    FOCAL_FIXED["calls_with_fix"], FOCAL_FIXED["elements_fixed"] = 0, 0     # count training only
    return rep


_MATCHER_NAN = "matrix contains invalid numeric entries"     # scipy linear_sum_assignment on a NaN/inf cost


class _BadBatch(Exception):
    """Raised by FtTrainer._step when the repo matcher meets a non-finite cost; caught in FtTrainer._run_step."""


def _finite(v):
    if torch.is_tensor(v):
        return bool(torch.isfinite(v.detach()).all())
    return math.isfinite(float(v))


class FtTrainer(Trainer):
    def __init__(self, *, ft, **kwargs):
        self.ft = dict(ft)
        self._t_mark = time.time()
        self._steps_mark = 0
        super().__init__(**kwargs)
        self.ds, self.cfg = self.ft["dataset"], self.ft["config"]
        self.paths = fc.load_paths(self.ft["paths_yaml"], [self.ft["dataset"]])
        self.paths["out_root"] = self.ft["out_root"]
        self.sp = fc.spec(self.ds)
        _, hold = self.sp.split_train()
        self.holdout_ids = hold[: self.ft["holdout_limit"]] if self.ft.get("holdout_limit") else hold
        self.f_hist = fc.model_file(self.paths, self.ds, self.cfg, "holdout_history.json")
        self.cap = int(self.max_epochs)
        hist = self._history()
        if hist["stopped_at"] is not None:                 # resumed after early stopping was decided
            self.max_epochs = int(hist["stopped_at"]) + 1
            logging.info(f"[FtTrainer] early stop already decided at epoch {hist['stopped_at']}")
        self._steps_mark = int(self.steps["train"])
        rep = getattr(unwrap_ddp_if_wrapped(self.model), "ft_report", None)
        if rep is not None and self.distributed_rank == 0:
            fc.save_json_atomic(fc.model_file(self.paths, self.ds, self.cfg, "params.json"), rep)
        self.f_skip = fc.model_file(self.paths, self.ds, self.cfg, "skipped_steps.json")
        self._bad_reason, self._bad_in_a_row = None, 0
        old = fc.load_json(self.f_skip)
        if old is not None and self.distributed_rank == 0:   # resumed: skips after the checkpoint will be re-run
            keep = [r for r in old["skipped"] if r["step"] < self._steps_mark]
            if len(keep) != len(old["skipped"]):
                old["skipped"] = keep
                fc.save_json_atomic(self.f_skip, old)
        self.f_focal = fc.model_file(self.paths, self.ds, self.cfg, "focal_fix.json")
        if torch.cuda.is_available() and str(self.device).startswith("cuda"):
            rep = focal_selftest(self.device)
            fc.log(f"{self.ds} {self.cfg}: focal-loss backward fix self-test OK {rep}")
            if self.distributed_rank == 0:
                fc.save_json_atomic(self.f_focal, {"fix": fc.FOCAL_BWD_FIX, "selftest": rep, "selftest_time": fc.now(),
                                                   "epochs": (fc.load_json(self.f_focal) or {}).get("epochs", {})})

    # ------------------------------------------------------------------------------------------
    # Non-finite guard (see the module docstring)
    def _step(self, batch, model, phase):
        if phase != "train" or self.gradient_accumulation_steps != 1:
            return super()._step(batch, model, phase)
        try:
            loss_dict, batch_size, step_losses = super()._step(batch, model, phase)
        except ValueError as e:
            if _MATCHER_NAN not in str(e):
                raise
            self._bad_reason = f"non-finite matching cost in the repo matcher ({e})"
            self.steps[phase] += 1                         # the repo counts the step after the loss; keep counting
            raise _BadBatch() from e
        (key, loss), = loss_dict.items()
        if not _finite(loss):
            # the repo would raise FloatingPointError before backward. A zero loss still runs backward through the
            # graph (so the DDP reducer finishes this iteration); _run_step then makes the optimizer step a no-op.
            self._bad_reason = f"non-finite loss ({float(loss.detach().float())})"
            loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0) * 0.0
            step_losses = {k: (v if _finite(v) else (torch.zeros_like(v) if torch.is_tensor(v) else 0.0))
                           for k, v in step_losses.items()}
            loss_dict = {key: loss}
        return loss_dict, batch_size, step_losses

    def _run_step(self, batch, phase, loss_mts, extra_loss_mts, raise_on_error=True):
        self._bad_reason = None
        try:
            super()._run_step(batch, phase, loss_mts, extra_loss_mts, raise_on_error)
        except _BadBatch:
            pass
        if phase != "train":
            return
        if self._bad_reason is None and not self._grads_finite():
            self._bad_reason = "non-finite gradients (the repo GradScaler skips this optimizer step)"
        if self._bad_reason is None:
            self._bad_in_a_row = 0
            return
        self._skip_this_step(phase)

    def _grads_finite(self):
        grads = [p.grad for p in unwrap_ddp_if_wrapped(self.model).parameters() if p.requires_grad and p.grad is not None]
        return not grads or bool(torch.stack([torch.isfinite(g).all() for g in grads]).all())

    def _skip_this_step(self, phase):
        """Make the coming optimizer step of the repo loop a no-op, log the skip, stop if training is broken."""
        model = unwrap_ddp_if_wrapped(self.model)
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if self.scaler.is_enabled():
            # GradScaler.step skips the optimizer step when a gradient is non-finite (and halves the scale), the
            # same path as an overflowing step. It needs at least one gradient, so one is set to NaN.
            p = named[0][1]
            if p.grad is None:
                p.grad = torch.full_like(p, float("nan"))
            else:
                p.grad.fill_(float("nan"))
        else:
            # no GradScaler (CPU test only): no gradients at all -> AdamW changes no parameter
            self.optim.zero_grad(set_to_none=True)
        bad_w = [n for n, p in named if not bool(torch.isfinite(p.detach()).all())]
        self._bad_in_a_row += 1
        log = fc.load_json(self.f_skip) or {"dataset": self.ds, "config": self.cfg, "guard": fc.TRAIN_GUARD,
                                            "max_consecutive": fc.SKIP_MAX_CONSECUTIVE,
                                            "max_total": fc.SKIP_MAX_TOTAL, "skipped": []}
        log["skipped"].append({"epoch": int(self.epoch), "step": int(self.steps[phase]) - 1,
                               "reason": self._bad_reason, "in_a_row": self._bad_in_a_row,
                               "grad_scale": float(self.scaler.get_scale()) if self.scaler.is_enabled() else None,
                               "non_finite_weights": len(bad_w), "time": fc.now()})
        if self.distributed_rank == 0:
            fc.save_json_atomic(self.f_skip, log)
        n = len(log["skipped"])
        fc.log(f"{self.ds} {self.cfg} epoch {int(self.epoch)} step {int(self.steps[phase]) - 1}: SKIPPED batch "
               f"({self._bad_reason}); {n} skipped so far, {self._bad_in_a_row} in a row")
        if bad_w:
            raise fc.PipelineError(f"{self.ds} {self.cfg}: {len(bad_w)} trainable tensors are non-finite "
                                   f"(e.g. {bad_w[:3]}); training is broken, see {self.f_skip.name}")
        if self._bad_in_a_row >= fc.SKIP_MAX_CONSECUTIVE:
            raise fc.PipelineError(f"{self.ds} {self.cfg}: {self._bad_in_a_row} bad batches in a row; "
                                   f"training is broken, see {self.f_skip.name}")
        if n > fc.SKIP_MAX_TOTAL:
            raise fc.PipelineError(f"{self.ds} {self.cfg}: {n} skipped batches > {fc.SKIP_MAX_TOTAL}; "
                                   f"see {self.f_skip.name}")

    def _n_skipped(self):
        log = fc.load_json(self.f_skip)
        return 0 if log is None else len(log["skipped"])

    # ------------------------------------------------------------------------------------------
    def _history(self):
        h = fc.load_json(self.f_hist)
        if h is None:
            h = {"dataset": self.ds, "config": self.cfg, "epoch_cap": self.cap, "patience": fc.PATIENCE,
                 "min_gain": fc.MIN_GAIN, "taus": fc.TAU_GRID, "holdout_images": len(self.holdout_ids),
                 "epochs": {}, "best_epoch": None, "best_score": None, "ref_score": None, "wait": 0,
                 "stopped_at": None}
        return h

    def run_val(self):
        epoch = int(self.epoch)
        hist = self._history()
        if str(epoch) in hist["epochs"]:
            logging.info(f"[FtTrainer] holdout of epoch {epoch} already evaluated, skip")
            return
        steps_now = int(self.steps["train"])
        train_sec = time.time() - self._t_mark
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
        model = unwrap_ddp_if_wrapped(self.model)
        was_training = model.training
        model.eval()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t0 = time.time()
        infer = ft_eval.Sam3Infer(model, self.device, self.sp.prompts)
        res = ft_eval.evaluate(infer, self.sp, self.paths, "train", self.holdout_ids,
                               f"{self.ds} {self.cfg} holdout epoch {epoch}")
        s = ft_eval.summarize(res["conf_tau"], self.sp)
        eval_sec = time.time() - t0
        del infer
        model.train(was_training)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        score = s["miou"]
        rec = {"score": score, "tau": s["tau"], "tau_index": s["tau_index"], "miou_0.5": s["miou_0.5"],
               "miou_by_tau": s["miou_by_tau"], "steps_total": steps_now,
               "steps_this_epoch": steps_now - self._steps_mark, "train_seconds": train_sec,
               "eval_seconds": eval_sec, "peak_gpu_gb_last_step": peak, "skipped_steps_total": self._n_skipped(),
               "focal_elements_fixed_this_session": FOCAL_FIXED["elements_fixed"],
               "focal_calls_with_fix_this_session": FOCAL_FIXED["calls_with_fix"],
               "time": fc.now()}
        is_best = hist["best_score"] is None or score > hist["best_score"]      # ties -> earlier epoch
        if is_best:
            meta = {"dataset": self.ds, "config": self.cfg, "epoch": epoch, "tau": s["tau"],
                    "tau_index": s["tau_index"], "holdout_miou": score, "steps": steps_now,
                    "sam3_sha256": fc.SAM3_CKPT_SHA256, "code_version": fc.CODE_VERSION}
            ft_model.save_best(model, fc.model_file(self.paths, self.ds, self.cfg, "best.pt"), meta)
            fc.save_npz_atomic(fc.model_file(self.paths, self.ds, self.cfg, "holdout_conf_tau.npz"),
                               ids=np.array(self.holdout_ids), taus=fc.TAUS, conf=res["conf_tau"].astype(np.int32, copy=False),
                               label_names=np.array(self.sp.names), epoch=np.int32(epoch))
            hist["best_epoch"], hist["best_score"] = epoch, score
        if hist["ref_score"] is None or score > hist["ref_score"] + fc.MIN_GAIN:
            hist["ref_score"], hist["wait"] = score, 0
        else:
            hist["wait"] += 1
        rec["is_best"], rec["wait"] = is_best, hist["wait"]
        hist["epochs"][str(epoch)] = rec
        stop = hist["wait"] >= fc.PATIENCE and epoch + 1 < self.max_epochs
        if stop:
            hist["stopped_at"] = epoch
            self.max_epochs = epoch + 1                    # the repo loop ends after this epoch
        last = epoch + 1 >= self.max_epochs
        best = {"dataset": self.ds, "config": self.cfg, "epoch": hist["best_epoch"],
                "tau": hist["epochs"][str(hist["best_epoch"])]["tau"],
                "tau_index": hist["epochs"][str(hist["best_epoch"])]["tau_index"],
                "holdout_miou": hist["best_score"],
                "holdout_miou_0.5": hist["epochs"][str(hist["best_epoch"])]["miou_0.5"],
                "epochs_run": len(hist["epochs"]), "epoch_cap": self.cap,
                "stopped_early": hist["stopped_at"] is not None,
                # reached the cap while the last epoch still gained > MIN_GAIN: more epochs might help
                "hit_cap": bool(last and hist["stopped_at"] is None and hist["wait"] == 0),
                "finished": bool(last)}
        if self.distributed_rank == 0:
            fc.save_json_atomic(self.f_hist, hist)
            foc = fc.load_json(self.f_focal) or {"fix": fc.FOCAL_BWD_FIX, "epochs": {}}
            foc.setdefault("epochs", {})[str(epoch)] = {
                "elements_fixed_this_session": FOCAL_FIXED["elements_fixed"],
                "calls_with_fix_this_session": FOCAL_FIXED["calls_with_fix"], "steps_total": steps_now,
                "time": fc.now()}
            fc.save_json_atomic(self.f_focal, foc)
            fc.save_json_atomic(fc.model_file(self.paths, self.ds, self.cfg, "best.json"), best)
        fc.log(f"{self.ds} {self.cfg} epoch {epoch}: holdout mIoU {score:.4f} at tau {s['tau']} "
               f"(0.5: {s['miou_0.5']:.4f}); best epoch {hist['best_epoch']} ({hist['best_score']:.4f}); "
               f"wait {hist['wait']}/{fc.PATIENCE}{'; EARLY STOP' if stop else ''}; "
               f"skipped batches {rec['skipped_steps_total']}; focal NaN entries fixed {FOCAL_FIXED['elements_fixed']}; "
               f"train {train_sec / 60:.1f} min, holdout {eval_sec / 60:.1f} min")
        self._t_mark, self._steps_mark = time.time(), steps_now
