# Experimental multi-GPU editing for one shot

**Off by default.** This mode has not been validated on multi-GPU hardware.
The layout below illustrates device assignment. Output agreement, memory
requirements and any speedup remain unverified. For normal use, follow the
[standard launcher or single-GPU setup](installation.md#3-check-and-start-the-servers).

The flags apply to one manually placed resident VDN-H3 worker on a host
with peer access between devices. `freedirector up` does not set either flag.
Keep the whole shot together during denoising.

For example, with eight NVIDIA GPUs allocated exclusively to this session,
use the same `FREEDIRECTOR_HOME` for all three commands. Start the first two in
separate terminals. Wait for both services to report ready before sending work.

```sh
python -m freedirector.worker A --gpu 0,1 --parallel-gpus 2,3,4,5 --parallel-ff
python -m freedirector.prompts serve --name E --gpu 6
FREEDIRECTOR_WORKER=A FREEDIRECTOR_HARNESS_GPU=7 freedirector status
```

Use the same worker and harness settings for the client that does the edit.
Check device visibility and free memory first. Do not run the automatic
launcher alongside this manual layout. Stop the two foreground servers with
Ctrl-C after the queue drains.

* The primary devices hold the transformer blocks as usual. Use a resident
  generator with staging, streaming and streamed weight budgets disabled.
* `--parallel-gpus` takes two or more additional, distinct devices with
  peer access. Each holds a full video VAE. The first also hosts the audio VAE.
  Independent codec windows run on the extra GPUs. H3 still handles padding,
  the posterior draw and the overlapping decode blends in their original order.
  The diffusion trajectory and attention span the entire shot.
* `--parallel-ff` also replicates each transformer block's feed-forward
  weights on every extra GPU. The active primary and the replicas each
  compute a different range of token rows. Short sequences run locally.
  Copies and temporary activations require additional headroom. Check memory
  and the actual link topology before using this option.
* Benchmark a representative shot after warmup. Compare decoded frames and
  latency on the same input, prompt, seed and step range. Matrix shapes
  can affect rounding even at identical precision. Communication may outweigh
  the saving. Omit `--parallel-ff` for VAE parallelism alone, or both options
  for the standard worker. Neither switch changes the number of sampling steps.
