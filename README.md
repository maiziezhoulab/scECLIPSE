# scECLIPSE

This repository implements the pipeline described in the scECLIPSE paper for robust ITH analysis from single-cell DNA data:

1. **Pairwise cell similarity construction** (SNV-only, CNA-only, or fused SNV+CNA), with explicit handling of **SNV missingness** and modality noise.
2. **Unsupervised pair mining** from the similarity matrix to obtain high-confidence **positive / negative** cell pairs for contrastive learning.
3. **Representation learning + clustering** using a VAE trained with an optional **contrastive objective**, followed by **GMM clustering** and latent visualizations.

---

## Repository layout

```
.
├── robust_cell_similarity_pipeline.py     # Similarity + fusion + pair mining + validation + plots
├── contrastive_vae_from_pairs.py                       # VAE (MSE or BCEWithLogits) + contrastive training
└── README.md
```

---

## Data format

The pipeline expects simulation-style folders with the following files:

### Required
- `true_cn_with_noise.tsv`  
  CNA matrix with metadata columns followed by per-cell columns. The script uses columns `[3:]` as cell names and transposes to `cells × bins`.

- `input_genotype.tsv`  
  SNV genotype matrix of shape `cells × SNVs`, containing values in `{0,1,3}`:
  - `0`: reference / no mutation
  - `1`: alternate / mutation present
  - `3`: missing (no signal)

### Optional (for diagnostics only)
- `true_cn.tsv`
- `true_genotype.tsv`

---

## Stage 1: Missingness-aware similarity + fusion + pair mining

For each experiment / replicate, the similarity script saves:
- Similarity matrices:
  - `snv_noisy.npy`
  - `cna_noisy.npy`
  - `combined_noisy.npy` (if fusion is used)
- Missingness diagnostics:
  - `snv_shared_counts.npy` (shared observed SNVs per pair)
  - `snv_confidence.npy` (confidence from shared support)
- Pair mining output:
  - `extracted_pairs.npz` (positive/negative pairs + implied thresholds + metadata)
- Validation summary:
  - `validation.json`
- Plots:
  - heatmap, within/between distributions, shared support distribution, pair purity.

### SNV similarity
For each cell pair `(i,j)`, SNV similarity is computed **only** on loci observed in **both** cells (no imputation). Low-support pairs are stabilized using **confidence shrinkage** toward a baseline mean similarity.

### Fusion
When both SNV and CNA similarities are available, fusion uses a **pair-specific weight** based on shared SNV support:
- high shared support → trust SNVs more
- low shared support → rely more on CNA

### Pair mining (unsupervised)
Pairs are mined using **top-K / bottom-K** similarity neighbors per cell under a minimum shared-support constraint. The script also reports “implied” global high/low thresholds for diagnostics and downstream compatibility.

---

## Stage 1 usage

### Typical usage (run both SNV-focused and CNA-focused folders)
```bash
python robust_cell_similarity_pipeline.py   --data-type both   --output-dir /PATH/TO/OUTPUT
```

### Options
- `--data-type {SNV,CNA,both}`  
  Which dataset folders to process.
- `--output-dir PATH`  
  Root output directory.
- `--do-bootstrap`  
  Enables bootstrap stability checks for implied thresholds (slower).

### Output directories (created under `--output-dir`)
```
results/{SNV|CNA}/{experiment}/repK/
contrastive_pairs/{SNV|CNA}/{experiment}/repK/
plots/{SNV|CNA}/{experiment}/repK/
```

---

## Stage 2–3: Contrastive VAE + clustering

The VAE script trains a VAE on one of:
- `SNV` features
- `CNA` features
- `combined` features (concatenation of CNA + SNV)

Optionally, it adds a contrastive hinge loss using the **precomputed similarity** and thresholds extracted in Stage 1.

### Reconstruction loss choice (important)
This script supports:
- `--recon_loss mse` (default): reconstruction via MSE; SNVs are z-scored (original behavior).
- `--recon_loss bce`: reconstruction via BCEWithLogits; SNVs are kept as **binary** `{0,1}` targets.

**Recommendation**
- Use `bce` for SNV-only training when SNV is treated as Bernoulli.
- Use `mse` for CNA-only or when using z-scored continuous features.

---

## Stage 2–3 usage

### VAE without contrastive learning
```bash
python contrastive_vae_from_pairs.py   --data_type SNV   --feature_type SNV   --experiment snv_5000   --rep rep1   --recon_loss bce
```

### VAE with contrastive learning (loads similarity + mined thresholds)
```bash
python contrastive_vae_from_pairs.py   --data_type SNV   --feature_type SNV   --experiment snv_5000   --rep rep1   --use_contrastive   --recon_loss bce
```

### Common options
- `--feature_type {SNV,CNA,combined}`  
  Which feature matrix the VAE consumes.
- `--use_contrastive`  
  Enables contrastive hinge loss from similarity matrix.
- `--contrastive_weight FLOAT`  
  Weight on the contrastive term.
- `--contrastive_temp FLOAT`  
  Temperature scaling applied to latent cosine similarities in the contrastive term.
- `--override_high_thresh`, `--override_low_thresh`  
  Manually override thresholds (otherwise loaded from `extracted_pairs.npz`).
- `--latent_dim`, `--hidden_dim`, `--beta`, `--epochs`, `--batch_size`, `--lr`, `--seed`

### Outputs
For each experiment/replicate, the script saves:
- `latent.npy` (latent means for each cell)
- `ari.txt`, `best_gmm_info.txt`, `best_gmm_pred.txt`
- `latent_space_PCA.png`
- `latent_space_UMAP.png` (if UMAP installed)
- `clusters.png` (scanpy UMAP plot)
- `latent_similarity.png` (heatmap of latent distances)
- `contrastive_stats.txt` (if `--use_contrastive`)

Output path:
```
{outdir}/{data_type}/{experiment}/{rep}/
```

---

## Validation and diagnostics

This repo supports the following diagnostics (aligned with the paper):
- **ARI** and **V-measure / clustering metrics** via clustering on `D = 1 - S`
- **Within vs between** clone similarity separation
- **Heatmaps** sorted by true labels and predicted labels
- **Latent distance visualization** (PCA/UMAP from VAE latents; and similarity script supports MDS/UMAP on `D` if added)

## Suggested workflow

1. Run similarity + pair mining:
   ```bash
   python missing_aware_similarity_pipeline.py --data-type both --output-dir <OUT>
   ```

2. Train VAE:
   - SNV (Bernoulli):
     ```bash
     python contrastive_vae_from_pairs.py --data_type SNV --feature_type SNV --recon_loss bce --use_contrastive
     ```
   - CNA (continuous):
     ```bash
     python contrastive_vae_from_pairs.py --data_type CNA --feature_type CNA --recon_loss mse --use_contrastive
     ```

3. Use the saved latents and clustering outputs for downstream analysis and figures.