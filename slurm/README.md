# Running on a SLURM cluster

1. Create a virtual environment on the cluster and install the repository: `pip install -e .`
2. Edit `train_segmentation.sh`: set `--account`, the GPU type your cluster uses (for example `--gpus-per-node=a100:1`), and any `module load` lines your cluster requires before activating the environment.
3. Create the log folder: `mkdir -p logs`
4. Submit one job per configuration so independent experiments run in parallel:

```bash
sbatch slurm/train_segmentation.sh configs/msd_spleen.yaml
sbatch slurm/train_segmentation.sh configs/brain_tumour_synthetic.yaml
```

Keep code and configs in your project folder, and point `out:` in each config to a scratch or project storage area for checkpoints and logs.
