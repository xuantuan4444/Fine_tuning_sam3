"""Diagnostic run (28/11): WHY does VOC A2 get non-finite gradients? (NOT part of the training pipeline)

What is known (thongtin_finetuning.md, log 28/11): in VOC A2 the repo GradScaler met non-finite gradients on
>= 166 of the first ~234 steps (its scale fell from 2^16 to exactly 0), then 0 * inf = NaN reached the weights.
The loss itself stayed finite. City A2 trained fine. This run finds the operation that produces the NaN.

  python ft_diag_nan.py --config paths.yaml                 # every run of DIAG_RUNS, one child process each
  python ft_diag_nan.py --config paths.yaml --one voc2012 A2 200

Each run = the REAL training of that model (same config, full fit set, same seed / data order / lr schedule as
ft_train.py) stopped after N steps, with, after every step (before the optimizer step):
  - which trainable tensors have non-finite gradients (as the GradScaler sees them), loss and its parts,
    GradScaler scale, whether the weights are finite, what the batch holds (classes, boxes, image size);
  - for the first MAX_ANOMALY steps with non-finite gradients, the SAME batch is run again (weights unchanged):
      (a) bf16 autocast under torch.autograd.detect_anomaly: the backward op that returns NaN first and the
          traceback of its forward call (= where in the repo code the NaN comes from);
      (b) fp32 (no autocast), no loss scaling: are the gradients finite there? (bf16 precision vs a real NaN)
    then the gradients are set back to non-finite, so the GradScaler skips the step exactly as in the real run
    and the rest of the trajectory is unchanged.
Nothing in outputs/ is written (only outputs/data_coco is read). Output: outputs_diag_nan/ (repo folder,
git-ignored): <ds>_<cfg>/<ds>_<cfg>_diag_nan.json, diag_nan_<ds>_<cfg>.log, diag_nan_summary.json.
"""
from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

import ft_common as fc

HERE = Path(__file__).resolve().parent
DIAG_ROOT = HERE / "outputs_diag_nan"
# (dataset, config, steps). VOC A2 broke at step ~235 (scale 0 needs >= 166 bad steps, so 200 shows the rate
# well before the weights break); City A2 = the model that trained fine (same code, reference rate); VOC A1
# tells whether the NaN source also hits A1 (only the segmentation head is trained there).
DIAG_RUNS = [("voc2012", "A2", 200), ("cityscapes", "A2", 200), ("voc2012", "A1", 100)]
# 28/11 run (before the fix): VOC A2 139/200 bad steps, all from the Triton focal-loss backward of the presence
# loss (gamma 0, saturated sigmoid -> 0 * inf); City A2 0/200, VOC A1 0/100. FtTrainer now carries the fix, so
# running this again checks it (expected: 0 bad steps everywhere; ft_trainer.FOCAL_FIXED counts fixed entries).
MAX_ANOMALY = 3
STEPS_ENV = "FT_DIAG_STEPS"


class _DiagDone(Exception):
    """Raised after N steps to leave the repo training loop."""


def _batch_info(saved):
    bd = next(iter(saved.values()))
    info = {"img": list(bd.img_batch.shape)}
    try:
        t, m = bd.find_targets[0], bd.find_metadatas[0]
        nb = [int(x) for x in t.num_boxes.tolist()]
        cats = [int(x) for x in m.original_category_id.tolist()]
        info["queries"] = len(nb)
        info["texts"] = list(bd.find_text_batch)[:80]
        info["boxes_per_category"] = {str(c): n for c, n in zip(cats, nb) if n}
        info["original_size"] = [int(x) for x in m.original_size[0].tolist()]
        b = t.boxes.reshape(-1, 4)
        info["n_boxes"] = int(b.shape[0])
        if b.shape[0]:
            info["min_box_w"], info["min_box_h"] = float(b[:, 2].min()), float(b[:, 3].min())
            info["max_box_w"], info["max_box_h"] = float(b[:, 2].max()), float(b[:, 3].max())
    except Exception as e:                                  # information only
        info["info_error"] = repr(e)
    return info


def _build_trainer_class():
    import torch
    import sam3.train.trainer as repo_trainer
    from ft_trainer import FOCAL_FIXED, FtTrainer, unwrap_ddp_if_wrapped

    class DiagTrainer(FtTrainer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._diag_setup(int(os.environ[STEPS_ENV]))

        def _diag_setup(self, n_steps):
            self._diag_n = n_steps
            self._diag_f = fc.model_file(self.paths, self.ds, self.cfg, "diag_nan.json")
            self._diag = {"dataset": self.ds, "config": self.cfg, "steps_planned": n_steps,
                          "max_anomaly": MAX_ANOMALY, "started": fc.now(), "steps": []}
            self._n_anom = 0

        def _named(self):
            return [(n, p) for n, p in unwrap_ddp_if_wrapped(self.model).named_parameters() if p.requires_grad]

        def _grad_state(self):
            named = self._named()
            with_grad = [(n, p.grad) for n, p in named if p.grad is not None]
            if not with_grad:
                return {"n_trainable": len(named), "n_with_grad": 0, "n_bad": 0, "bad": []}
            fin = torch.stack([torch.isfinite(g).all() for _, g in with_grad]).cpu().tolist()
            bad = [(n, g) for (n, g), f in zip(with_grad, fin) if not f]
            return {"n_trainable": len(named), "n_with_grad": len(with_grad), "n_bad": len(bad),
                    "bad": [{"name": n, "nan": int(torch.isnan(g).sum()), "inf": int(torch.isinf(g).sum()),
                             "numel": g.numel()} for n, g in bad[:12]]}

        def _weights_finite(self):
            return bool(torch.stack([torch.isfinite(p.detach()).all() for _, p in self._named()]).all())

        def _rerun(self, saved, phase, amp, anomaly):
            """Forward + backward of the same batch again (no loss scaling); -> what happened."""
            out = {"bf16_autocast": amp, "anomaly": anomaly}
            self.optim.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            steps0 = int(self.steps[phase])
            amp_ctx = (torch.amp.autocast(device_type="cuda", enabled=True,
                                          dtype=repo_trainer.get_amp_type(self.optim_conf.amp.amp_dtype))
                       if amp else contextlib.nullcontext())
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try:
                    no_sync = self.model.no_sync() if hasattr(self.model, "no_sync") else contextlib.nullcontext()
                    anom = torch.autograd.detect_anomaly(check_nan=True) if anomaly else contextlib.nullcontext()
                    with no_sync, anom:
                        with amp_ctx:
                            loss_dict, _, parts = repo_trainer.Trainer._step(self, dict(saved), self.model, phase)
                        (_, loss), = loss_dict.items()
                        out["loss"] = float(loss.detach().float())
                        out["non_finite_loss_parts"] = sorted(
                            k for k, v in parts.items() if torch.is_tensor(v) and not torch.isfinite(v.detach()).all())
                        loss.backward()
                    g = self._grad_state()
                    out["result"] = "backward finished"
                    out["n_bad_grads"], out["bad_grads"] = g["n_bad"], [b["name"] for b in g["bad"]]
                except torch.cuda.OutOfMemoryError as e:
                    out["result"] = "out of GPU memory"
                    out["error"] = str(e)[:500]
                except RuntimeError as e:
                    out["result"] = "RuntimeError"
                    out["error"] = str(e)[:3000]
                out["warnings"] = [str(x.message)[:20000] for x in w
                                   if "Traceback of forward call" in str(x.message) or "Error detected" in str(x.message)]
            self.steps[phase] = steps0                     # the repo _step counted the rerun as a step
            self.optim.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return out

        def _run_step(self, batch, phase, loss_mts, extra_loss_mts, raise_on_error=True):
            if phase != "train":
                return super()._run_step(batch, phase, loss_mts, extra_loss_mts, raise_on_error)
            saved = dict(batch)                           # CPU batch; the repo _step copies it to the GPU
            info = _batch_info(saved)
            t0 = time.time()
            super()._run_step(batch, phase, loss_mts, extra_loss_mts, raise_on_error)
            step = int(self.steps[phase]) - 1
            g = self._grad_state()
            rec = {"step": step, "epoch": int(self.epoch),
                   "loss": float(next(iter(loss_mts.values())).val) if loss_mts else None,
                   "grad_scale": float(self.scaler.get_scale()) if self.scaler.is_enabled() else None,
                   "weights_finite": self._weights_finite(), "n_with_grad": g["n_with_grad"],
                   "n_bad_grads": g["n_bad"], "batch": info, "step_seconds": time.time() - t0,
                   "focal_elements_fixed_total": FOCAL_FIXED["elements_fixed"]}
            if g["n_bad"]:
                rec["bad_grads"] = g["bad"]
                rec["loss_parts"] = {k: float(m.val) for k, m in extra_loss_mts.items()}
                if self._n_anom < MAX_ANOMALY:
                    self._n_anom += 1
                    named = self._named()
                    rec["rerun_bf16_anomaly"] = self._rerun(saved, phase, amp=True, anomaly=True)
                    rec["rerun_fp32"] = self._rerun(saved, phase, amp=False, anomaly=False)
                    # back to the real run: non-finite gradients -> the GradScaler skips this step as it did
                    p = named[0][1]
                    p.grad = torch.full_like(p, float("nan"))
                    fc.log(f"{self.ds} {self.cfg} step {step}: non-finite gradients in {g['n_bad']} tensors; "
                           f"anomaly rerun: {rec['rerun_bf16_anomaly'].get('result')}; "
                           f"fp32 rerun: {rec['rerun_fp32'].get('result')} "
                           f"({rec['rerun_fp32'].get('n_bad_grads')} bad)")
            self._diag["steps"].append(rec)
            if step % 10 == 0 or g["n_bad"] or step + 1 >= self._diag_n:
                st = self._diag["steps"]
                self._diag["n_steps"] = len(st)
                self._diag["n_bad_steps"] = sum(1 for r in st if r["n_bad_grads"])
                self._diag["first_bad_step"] = next((r["step"] for r in st if r["n_bad_grads"]), None)
                self._diag["updated"] = fc.now()
                fc.save_json_atomic(self._diag_f, self._diag)
            if step % 25 == 0:
                fc.log(f"{self.ds} {self.cfg} step {step}: loss {rec['loss']:.1f}, bad grad tensors {g['n_bad']}, "
                       f"scale {rec['grad_scale']}, bad steps so far {sum(1 for r in self._diag['steps'] if r['n_bad_grads'])}")
            if step + 1 >= self._diag_n:
                raise _DiagDone()

    return DiagTrainer


def __getattr__(name):                     # Hydra target "ft_diag_nan.DiagTrainer" (built lazily: needs sam3)
    if name == "DiagTrainer":
        cls = _build_trainer_class()
        globals()["DiagTrainer"] = cls
        return cls
    raise AttributeError(name)


# ----------------------------------------------------------------------------------------------
def run_one(config, ds, cfg, n_steps):
    import torch
    import ft_prepare_data
    import ft_train
    import ft_diag_nan as me                   # the module object Hydra will import (not __main__)
    from sam3.train.utils.train_utils import register_omegaconf_resolvers
    try:
        register_omegaconf_resolvers()
    except Exception:
        pass
    paths = fc.load_paths(config, [ds])
    ann, _, _ = ft_prepare_data.coco_paths(paths, ds)
    fc.need(ann, f"{ds} COCO file of the real run (outputs/data_coco)")
    paths["coco_root"] = str(ann.parent)       # read the prepared data of the real run ...
    paths["out_root"] = str(DIAG_ROOT)         # ... write only to outputs_diag_nan/
    run_dir = fc.model_dir(paths, ds, cfg)
    assert DIAG_ROOT in run_dir.parents, run_dir
    if run_dir.exists():
        shutil.rmtree(run_dir)
    c, run_dir = ft_train.build_config(paths, ds, cfg)          # = the real run (no limits)
    c.trainer._target_ = "ft_diag_nan.DiagTrainer"
    if not torch.cuda.is_available():
        raise fc.PipelineError("no GPU")
    os.environ[STEPS_ENV] = str(n_steps)
    from sam3.train.train import single_proc_run
    fc.log(f"diag {ds} {cfg}: real training config, stop after {n_steps} steps -> {run_dir}")
    try:
        single_proc_run(local_rank=0, main_port=ft_train.free_port(), cfg=c, world_size=1)
    except me._DiagDone:
        pass
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    d = fc.load_json(fc.model_file(paths, ds, cfg, "diag_nan.json"))
    fc.log(f"diag {ds} {cfg}: {d['n_steps']} steps, {d['n_bad_steps']} with non-finite gradients "
           f"(first at step {d['first_bad_step']})")


def summarize():
    out = {"created": fc.now(), "runs": {}}
    for ds, cfg, n in DIAG_RUNS:
        d = fc.load_json(DIAG_ROOT / f"{ds}_{cfg}" / f"{ds}_{cfg}_diag_nan.json")
        if d is None:
            out["runs"][f"{ds}_{cfg}"] = "no output"
            continue
        st = d["steps"]
        reruns = [{"step": r["step"],
                   "anomaly_result": r["rerun_bf16_anomaly"].get("result"),
                   "anomaly_error": (r["rerun_bf16_anomaly"].get("error") or "")[:300],
                   "fp32_result": r["rerun_fp32"].get("result"),
                   "fp32_bad_grads": r["rerun_fp32"].get("n_bad_grads")}
                  for r in st if "rerun_bf16_anomaly" in r]
        out["runs"][f"{ds}_{cfg}"] = {
            "steps": len(st), "bad_steps": sum(1 for r in st if r["n_bad_grads"]),
            "first_bad_step": d.get("first_bad_step"),
            "bad_steps_list": [r["step"] for r in st if r["n_bad_grads"]][:300],
            "final_grad_scale": st[-1]["grad_scale"] if st else None,
            "weights_finite_at_end": st[-1]["weights_finite"] if st else None,
            "focal_elements_fixed": st[-1].get("focal_elements_fixed_total") if st else None,
            "reruns": reruns}
    fc.save_json_atomic(DIAG_ROOT / "diag_nan_summary.json", out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--one", nargs=3, metavar=("DATASET", "CFG", "STEPS"))
    args = ap.parse_args()
    if args.one:
        ds, cfg, n = args.one
        assert ds in fc.DATASETS and cfg in fc.FT_CONFIGS, args.one
        run_one(args.config, ds, cfg, int(n))
        return
    DIAG_ROOT.mkdir(exist_ok=True)
    for ds, cfg, n in DIAG_RUNS:
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--config", args.config, "--one", ds, cfg, str(n)]
        fc.log("$ " + " ".join(cmd))
        t0 = time.time()
        with open(DIAG_ROOT / f"diag_nan_{ds}_{cfg}.log", "w", encoding="utf-8") as lf:
            p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            for chunk in iter(lambda: p.stdout.read1(4096), b""):
                txt = chunk.decode("utf-8", "replace")
                sys.stdout.write(txt)
                sys.stdout.flush()
                lf.write(txt)
            rc = p.wait()
        fc.log(f"diag {ds} {cfg}: exit code {rc} after {(time.time() - t0) / 60:.1f} min")
    s = summarize()
    fc.log("SUMMARY (outputs_diag_nan/diag_nan_summary.json):")
    for k, v in s["runs"].items():
        if isinstance(v, str):
            fc.log(f"  {k}: {v}")
            continue
        fc.log(f"  {k}: {v['bad_steps']}/{v['steps']} steps with non-finite gradients (first {v['first_bad_step']}), "
               f"final scale {v['final_grad_scale']}, weights finite {v['weights_finite_at_end']}, "
               f"focal NaN entries fixed {v['focal_elements_fixed']}")
        for r in v["reruns"]:
            fc.log(f"    step {r['step']}: anomaly -> {r['anomaly_result']}: {r['anomaly_error'][:160]}")
            fc.log(f"    step {r['step']}: fp32 -> {r['fp32_result']}, bad grad tensors {r['fp32_bad_grads']}")
    fc.log("DIAG DONE")


if __name__ == "__main__":
    os.environ.setdefault("HYDRA_FULL_ERROR", "1")
    fc.run_main(main)
