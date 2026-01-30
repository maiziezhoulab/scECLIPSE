import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score

import scanpy as sc
import anndata

try:
    from umap import UMAP
    HAS_UMAP = True
except Exception:
    HAS_UMAP = False


def set_seed(seed: int = 0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_simulation_data(data_path: str, data_type: str = 'SNV', recon_loss: str = 'mse'):
    """
    Loads simulation inputs and returns (X, true_labels, n_clusters, cell_names).
    """
    print(f"[DATA] Loading from: {data_path}")
    print(f"[DATA] Feature type: {data_type}")
    print(f"[DATA] Recon loss: {recon_loss}")

    # CNA
    cna_file = os.path.join(data_path, 'true_cn_with_noise.tsv')
    cna_df = pd.read_csv(cna_file, sep='\t')
    cell_names = cna_df.columns[3:].tolist()
    cna_df = cna_df[cell_names].T  # cells x bins

    # SNV
    snv_file = os.path.join(data_path, 'input_genotype.tsv')
    snv_df_raw = pd.read_csv(snv_file, sep='\t', header=None)

    # Impute missing val (3) to 0
    missing_count = int((snv_df_raw.values == 3).sum())
    total_count = int(snv_df_raw.values.size)
    snv_df = snv_df_raw.replace(3, 0)

    # ground truth labels
    true_labels = []
    for cell in cell_names:
        cluster_num = int(cell.split('_')[0].replace('cluster', ''))
        true_labels.append(cluster_num)
    true_labels = np.array(true_labels, dtype=np.int32)
    n_clusters = len(np.unique(true_labels))

    print(f"[DATA] CNA shape: {cna_df.shape} (cells × bins)")
    print(f"[DATA] SNV shape: {snv_df.shape} (cells × SNVs)")
    print(f"[DATA] Missing SNVs: {missing_count}/{total_count} ({100*missing_count/total_count:.1f}%)")
    print(f"[DATA] Ground truth: {n_clusters} clusters")

    # Choose features
    if data_type == 'SNV':
        X = snv_df.values
        print(f"[DATA] Using SNV features: {X.shape}")
    elif data_type == 'CNA':
        X = cna_df.values
        print(f"[DATA] Using CNA features: {X.shape}")
    else:
        X = np.hstack([cna_df.values, snv_df.values])
        print(f"[DATA] Using combined CNA+SNV features: {X.shape}")

    # Normalize data
    if data_type == 'CNA':
        X = np.log1p(X)
        X = (X - X.mean(axis=0, keepdims=True)) / (X.std(axis=0, keepdims=True) + 1e-8)
        X = X.astype(np.float32, copy=False)
        print(f"[DATA] Normalized CNA range: [{X.min():.3f}, {X.max():.3f}]")

    elif data_type == 'SNV':
        if recon_loss == 'bce':
            # Keep binary targets for BCEWithLogits
            X = X.astype(np.float32, copy=False)
            print(f"[DATA] SNV kept binary for BCE. Range: [{X.min():.3f}, {X.max():.3f}]")
        else:
            # Original behavior for MSE
            X = (X - X.mean(axis=0, keepdims=True)) / (X.std(axis=0, keepdims=True) + 1e-8)
            X = X.astype(np.float32, copy=False)
            print(f"[DATA] Normalized SNV range: [{X.min():.3f}, {X.max():.3f}]")

    else:
        # Combined: normalize CNA; SNV part depends on recon_loss
        cna_norm = np.log1p(cna_df.values)
        cna_norm = (cna_norm - cna_norm.mean(axis=0, keepdims=True)) / (cna_norm.std(axis=0, keepdims=True) + 1e-8)

        if recon_loss == 'bce':
            snv_norm = snv_df.values.astype(np.float32, copy=False)  # keep 0/1
        else:
            snv_vals = snv_df.values
            snv_norm = (snv_vals - snv_vals.mean(axis=0, keepdims=True)) / (snv_vals.std(axis=0, keepdims=True) + 1e-8)
            snv_norm = snv_norm.astype(np.float32, copy=False)

        X = np.hstack([cna_norm.astype(np.float32, copy=False), snv_norm]).astype(np.float32, copy=False)
        print(f"[DATA] Normalized combined range: [{X.min():.3f}, {X.max():.3f}]")

    return X, true_labels, n_clusters, cell_names


def load_similarity_and_thresholds(data_type_folder: str, subdirectory: str, replicate: str):
    sim_dir = Path('/home/qinh3/stDNA/adaptive_weighting_analysis/results')
    sim_file = sim_dir / data_type_folder / subdirectory / replicate / 'combined_noisy.npy'

    if not sim_file.exists():
        raise FileNotFoundError(f"Similarity file not found: {sim_file}")

    similarity = np.load(sim_file)
    print(f"[SIM] Loaded similarity from: {sim_file}")
    print(f"[SIM] Shape: {similarity.shape}")
    print(f"[SIM] Range: [{similarity.min():.4f}, {similarity.max():.4f}]")

    # Load optimal thresholds
    pairs_dir = Path('/home/qinh3/stDNA/adaptive_weighting_analysis/contrastive_pairs')
    pairs_file = pairs_dir / data_type_folder / subdirectory / replicate / 'extracted_pairs.npz'

    if not pairs_file.exists():
        print(f"[WARN] Pairs file not found: {pairs_file}")
        print(f"[WARN] Using default thresholds")
        # Fallback to percentile-based thresholds
        tri = similarity[np.triu_indices_from(similarity, k=1)]
        high_thresh = float(np.percentile(tri, 90))
        low_thresh = float(np.percentile(tri, 10))
        method = 'fallback_percentile'
    else:
        pairs_data = np.load(pairs_file, allow_pickle=True)
        high_thresh = float(pairs_data['high_threshold'])
        low_thresh = float(pairs_data['low_threshold'])
        method = str(pairs_data['method'])
        print(f"[THRESH] Loaded thresholds from: {pairs_file}")
        print(f"[THRESH] High: {high_thresh:.4f}, Low: {low_thresh:.4f}")
        print(f"[THRESH] Method: {method}")

        # Print pair counts
        n_pos = len(pairs_data['positive_pairs'])
        n_neg = len(pairs_data['negative_pairs'])
        n_neu = len(pairs_data['neutral_pairs'])
        print(f"[PAIRS] Positive: {n_pos}, Negative: {n_neg}, Neutral: {n_neu}")

    return similarity, high_thresh, low_thresh, method


class Encoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
        )
        self.fc_mean = nn.Linear(hidden_dim, latent_dim)
        self.fc_logv = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor):
        h = self.net(x)
        return self.fc_mean(h), self.fc_logv(h)


class Decoder(nn.Module):
    def __init__(self, latent_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z: torch.Tensor):
        return self.net(z)


class VAE(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.encoder = Encoder(input_dim, hidden_dim, latent_dim)
        self.decoder = Decoder(latent_dim, hidden_dim, input_dim)

    def reparameterize(self, mean: torch.Tensor, logv: torch.Tensor):
        std = torch.exp(0.5 * logv)
        eps = torch.randn_like(std)
        return mean + eps * std

    def encode(self, x: torch.Tensor):
        mean, logv = self.encoder(x)
        return mean, logv

    def forward(self, x: torch.Tensor):
        mean, logv = self.encoder(x)
        z = self.reparameterize(mean, logv)
        x_hat = self.decoder(z)
        return x_hat, mean, logv, z


def contrastive_hinge(
    mean_batch: torch.Tensor,
    Z_all: torch.Tensor,
    batch_idx: torch.Tensor,
    high_mask: torch.Tensor,
    low_mask: torch.Tensor,
    high_thresh: float,
    low_thresh: float,
    temp: float,
):
    sims = mean_batch @ Z_all.T
    if temp is not None and temp > 0 and temp != 1.0:
        sims = sims / temp

    B = sims.size(0)
    self_mask = torch.zeros_like(sims, dtype=torch.bool)
    self_mask[torch.arange(B), batch_idx.to(sims.device)] = True
    sims = sims.masked_fill(self_mask, 0.0)

    pos_sims = sims[high_mask]
    neg_sims = sims[low_mask]

    pos_loss = torch.relu(high_thresh - pos_sims).pow(2).mean() if pos_sims.numel() else sims.new_tensor(0.0)
    neg_loss = torch.relu(neg_sims - low_thresh).pow(2).mean() if neg_sims.numel() else sims.new_tensor(0.0)
    return pos_loss + neg_loss, sims


def train_with_contrastive(
    X: np.ndarray,
    hidden_dim: int,
    latent_dim: int,
    beta: float,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    use_contrastive: bool,
    cos_sim,
    high_thresh: float,
    low_thresh: float,
    contrastive_weight: float,
    contrastive_temp: float,
    recon_loss: str = 'mse',
):
    model = VAE(X.shape[1], hidden_dim, latent_dim).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)

    ds = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.arange(X.shape[0]))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    if use_contrastive and cos_sim is not None:
        cos_t = torch.tensor(cos_sim, dtype=torch.float32, device=device)
        N = cos_t.size(0)
        eye = torch.eye(N, device=device, dtype=torch.bool)
        high_mask_global = (cos_t >= high_thresh) & (~eye)
        low_mask_global = (cos_t <= low_thresh) & (~eye)

        n_high = high_mask_global.sum().item()
        n_low = low_mask_global.sum().item()
        total_pairs = N * (N - 1)
        print(f"[MASK] Positive pairs (>= {high_thresh:.4f}): {n_high} ({100*n_high/total_pairs:.2f}%)")
        print(f"[MASK] Negative pairs (<= {low_thresh:.4f}): {n_low} ({100*n_low/total_pairs:.2f}%)")
        print(f"[MASK] Neutral pairs: {total_pairs - n_high - n_low} ({100*(total_pairs-n_high-n_low)/total_pairs:.2f}%)")
    else:
        high_mask_global = low_mask_global = None
        use_contrastive = False

    last_diag = None
    model.train()

    for ep in range(epochs):
        if use_contrastive:
            with torch.no_grad():
                x_all = torch.tensor(X, dtype=torch.float32, device=device)
                mean_all, _ = model.encode(x_all)
                MEAN_all = mean_all.detach()

        tot_loss = 0.0
        tot_recon = 0.0
        tot_kld = 0.0
        loss_ct_print = 0.0

        for xb, idxb in dl:
            xb = xb.to(device)
            idxb = idxb.to(device)

            opt.zero_grad()
            x_hat, mean, logv, _z = model(xb)

            # --- Reconstruction loss (ONLY functional change) ---
            if recon_loss == 'bce':
                recon = nn.functional.binary_cross_entropy_with_logits(x_hat, xb, reduction='mean')
            else:
                recon = nn.functional.mse_loss(x_hat, xb, reduction='mean')

            kld = -0.5 * torch.mean(1 + logv - mean.pow(2) - logv.exp())
            loss = recon + beta * kld

            if use_contrastive:
                pos_mask_b = high_mask_global[idxb]
                neg_mask_b = low_mask_global[idxb]
                loss_ct, _sims = contrastive_hinge(
                    mean, MEAN_all, idxb,
                    pos_mask_b, neg_mask_b,
                    high_thresh, low_thresh,
                    contrastive_temp
                )
                loss = loss + contrastive_weight * loss_ct
                loss_ct_print += contrastive_weight * loss_ct.item()

                if (ep + 1) % max(1, epochs // 10) == 0:
                    with torch.no_grad():
                        cos_local = mean @ MEAN_all.T
                        if contrastive_temp is not None and contrastive_temp > 0 and contrastive_temp != 1.0:
                            cos_local = cos_local / contrastive_temp
                        avg_pos = cos_local[pos_mask_b].mean().item() if pos_mask_b.any() else float('nan')
                        avg_neg = cos_local[neg_mask_b].mean().item() if neg_mask_b.any() else float('nan')
                        last_diag = (avg_pos, avg_neg)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

            tot_loss += loss.item()
            tot_recon += recon.item()
            tot_kld += kld.item()

        if (ep + 1) % max(1, epochs // 10) == 0:
            if use_contrastive:
                print(
                    f"[Train] Epoch {ep+1}/{epochs} loss={tot_loss/len(dl):.6f} "
                    f"recon={tot_recon/len(dl):.6f} kld={tot_kld/len(dl):.6f} "
                    f"contrastive={loss_ct_print/len(dl):.4f}"
                )
            else:
                print(
                    f"[Train] Epoch {ep+1}/{epochs} loss={tot_loss/len(dl):.6f} "
                    f"recon={tot_recon/len(dl):.6f} kld={tot_kld/len(dl):.6f}"
                )

    # latent representation with deterministic mean
    model.eval()
    with torch.no_grad():
        x_all = torch.tensor(X, dtype=torch.float32, device=device)
        mean, _logv = model.encode(x_all)
    Z = mean.detach().cpu().numpy()
    return model, Z, last_diag


def plot_latent_2in1(Z2, y_true, y_pred, title, out_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.scatter(Z2[:, 0], Z2[:, 1], c=y_true, cmap='tab10', s=6)
    ax1.set_title('Ground Truth')
    ax1.set_xlabel('Dim1')
    ax1.set_ylabel('Dim2')

    ax2.scatter(Z2[:, 0], Z2[:, 1], c=y_pred, cmap='tab10', s=6)
    ax2.set_title('Predicted')
    ax2.set_xlabel('Dim1')
    ax2.set_ylabel('Dim2')

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_similarity_heatmap(latents, clusters, out_path, title='Latent Similarity (Heatmap)'):
    from scipy.spatial.distance import cdist

    dist = cdist(latents, latents, metric='euclidean')
    if dist.max() > dist.min():
        sim = 1 - (dist - dist.min()) / (dist.max() - dist.min())
    else:
        sim = np.ones_like(dist)

    order = np.argsort(clusters)
    sorted_sim = sim[order][:, order]
    sorted_clusts = clusters[order]

    n = sorted_sim.shape[0]
    diag_mask = np.eye(n, dtype=bool)
    vals = sorted_sim[~diag_mask]
    vmin, vmax = (vals.min(), vals.max()) if vals.size else (0.0, 1.0)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        sorted_sim,
        mask=diag_mask,
        cmap='viridis',
        vmin=vmin,
        vmax=vmax,
        cbar_kws={'label': 'Similarity'},
        square=True,
        xticklabels=False,
        yticklabels=False,
    )
    _, counts = np.unique(sorted_clusts, return_counts=True)
    for b in np.cumsum(counts)[:-1]:
        plt.axhline(b, color='white', linewidth=2)
        plt.axvline(b, color='white', linewidth=2)

    plt.title(title)
    plt.xlabel('Cells (sorted by cluster)')
    plt.ylabel('Cells (sorted by cluster)')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()

    # Data
    ap.add_argument(
        '--data_root',
        type=str,
        default='PATH/TO/DATA',
        help='Root directory containing SNVs_focused and CNAs_focused_V2',
    )
    ap.add_argument(
        '--data_type',
        type=str,
        default='SNV',
        choices=['SNV', 'CNA'],
        help='Which data type folder to use (SNV or CNA focused).',
    )
    ap.add_argument(
        '--experiment',
        type=str,
        default='all',
        help='Experiment to run: all, clone_2, clone_4, clone_6, cell_100, cell_200, etc.',
    )
    ap.add_argument(
        '--rep',
        type=str,
        default='all',
        help='Replicate: rep1, rep2, rep3, rep4, rep5, or all (default: all).',
    )

    # Model
    ap.add_argument('--latent_dim', type=int, default=16)
    ap.add_argument('--hidden_dim', type=int, default=512)
    ap.add_argument('--beta', type=float, default=0.5, help='KLD weight')
    ap.add_argument('--epochs', type=int, default=800)
    ap.add_argument('--batch_size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=0)

    ap.add_argument(
        '--recon_loss',
        type=str,
        default='mse',
        choices=['mse', 'bce'],
        help='Reconstruction loss: mse (default) or bce (BCEWithLogits).',
    )

    # select to use contrastive
    ap.add_argument(
        '--use_contrastive',
        action='store_true',
        help='Enable contrastive loss using pre-computed similarities',
    )
    ap.add_argument('--contrastive_weight', type=float, default=1.0, help='Weight for contrastive loss')
    ap.add_argument(
        '--contrastive_temp',
        type=float,
        default=1.0,
        help='Temperature to scale cosine sims in contrastive loss; 1.0 = no scaling',
    )
    ap.add_argument('--override_high_thresh', type=float, default=None)
    ap.add_argument('--override_low_thresh', type=float, default=None)

    # Feature selection
    ap.add_argument(
        '--feature_type',
        type=str,
        default='combined',
        choices=['SNV', 'CNA', 'combined'],
        help='Which features to use for VAE: SNV only, CNA only, or combined',
    )

    # Outputs
    ap.add_argument(
        '--outdir',
        type=str,
        default='/home/qinh3/stDNA/adaptive_weighting_analysis/contrastive_vae_results_new_paper',
    )

    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Determine data root based on data_type
    if args.data_type == 'SNV':
        data_root = os.path.join(args.data_root, 'SNVs_focused')
    else:
        data_root = os.path.join(args.data_root, 'CNAs_focused_V2')

    # Determine which experiments to run
    if args.data_type == 'SNV':
        all_experiments = [
            'clone_2', 'clone_4', 'clone_6', 
            'cell_100', 'cell_200', 
            'snv_1000', 'snv_5000', 'snv_10000',
            'cna_500',
            'fn_0.1', 'fn_0.3',
            'fp_1e-2', 'fp_1e-4', 'fp_1e-5',
            'miss_0.1', 'miss_0.3',
            'sd_0.3', 'sd_1'
        ]
    else:
        all_experiments = [
            'clone_2', 'clone_4', 'clone_6',
            'cell_500', 'cell_750', 'cell_1000',
            'cna_100', 'cna_200', 'cna_300',
            'snv_50', 'snv_150', 'snv_300',
            'fn_0.5', 'fn_0.6', 'fn_0.7',
            'fp_1e-4', 'fp_1e-5', 'fp_1e-6',
            'miss_0.75', 'miss_0.85', 'miss_0.95',
            'sd_0.3', 'sd_1.0',
        ]

    experiments = all_experiments if args.experiment == 'all' else [args.experiment]
    replicates = ['rep1', 'rep2', 'rep3', 'rep4', 'rep5'] if args.rep == 'all' else [args.rep]

    print(f"[INFO] Running on experiments: {experiments}")
    print(f"[INFO] Replicates: {replicates}")
    print(f"[INFO] Data type folder: {args.data_type}")
    print(f"[INFO] Feature type: {args.feature_type}")
    print(f"[INFO] Recon loss: {args.recon_loss}")
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Use contrastive: {args.use_contrastive}")

    for exp in experiments:
        for rep in replicates:
            print(f"\n{'='*80}")
            print(f"[EXPERIMENT] {args.data_type}/{exp}/{rep}")
            print(f"{'='*80}")

            data_path = os.path.join(data_root, exp, rep)
            if not os.path.exists(data_path):
                print(f"[SKIP] Path does not exist: {data_path}")
                continue

            try:
                X, gt, n_clusters, _cell_names = load_simulation_data(
                    data_path, args.feature_type, recon_loss=args.recon_loss
                )

                # Load similarity/thresholds if contrastive
                cos_sim = None
                high_thresh = args.override_high_thresh
                low_thresh = args.override_low_thresh
                method = 'manual'

                if args.use_contrastive:
                    cos_sim, loaded_high, loaded_low, method = load_similarity_and_thresholds(
                        args.data_type, exp, rep
                    )
                    if high_thresh is None:
                        high_thresh = loaded_high
                    if low_thresh is None:
                        low_thresh = loaded_low

                # Train VAE
                model, Z, diag = train_with_contrastive(
                    X=X,
                    hidden_dim=args.hidden_dim,
                    latent_dim=args.latent_dim,
                    beta=args.beta,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    device=device,
                    use_contrastive=args.use_contrastive,
                    cos_sim=cos_sim,
                    high_thresh=high_thresh,
                    low_thresh=low_thresh,
                    contrastive_weight=args.contrastive_weight,
                    contrastive_temp=args.contrastive_temp,
                    recon_loss=args.recon_loss,
                )

                # Output dir
                outdir = Path(args.outdir) / args.data_type / exp / rep
                outdir.mkdir(parents=True, exist_ok=True)

                np.save(outdir / 'latent.npy', Z)
                print('[SAVE]', outdir / 'latent.npy')

                # Cluster with GMM using ground truth cluster count
                print(f"[CLUSTER] Running GMM with n_components={n_clusters}")
                gmm = GaussianMixture(n_components=n_clusters, random_state=args.seed)
                y_pred = gmm.fit_predict(Z)
                ari = adjusted_rand_score(gt, y_pred)
                print(f"[RESULT] ARI = {ari:.4f}")

                # Save clustering results
                with open(outdir / 'best_gmm_info.txt', 'w') as f:
                    f.write('n_clusters\tARI\n')
                    f.write(f'{n_clusters}\t{ari:.4f}\n')
                with open(outdir / 'best_gmm_pred.txt', 'w') as f:
                    for v in y_pred:
                        f.write(f'{int(v)}\n')
                with open(outdir / 'ari.txt', 'w') as f:
                    f.write(f'{ari:.4f}\n')

                print('[SAVE]', outdir / 'best_gmm_info.txt')
                print('[SAVE]', outdir / 'best_gmm_pred.txt')
                print('[SAVE]', outdir / 'ari.txt')

                # 2D visuals
                pca2 = PCA(n_components=2).fit_transform(Z)
                plot_latent_2in1(
                    pca2, gt, y_pred, f'Latent Space (PCA) - {exp}', out_path=outdir / 'latent_space_PCA.png'
                )
                print('[SAVE]', outdir / 'latent_space_PCA.png')

                if HAS_UMAP:
                    umap2 = UMAP(n_components=2, random_state=42).fit_transform(Z)
                    plot_latent_2in1(
                        umap2, gt, y_pred, f'Latent Space (UMAP) - {exp}', out_path=outdir / 'latent_space_UMAP.png'
                    )
                    print('[SAVE]', outdir / 'latent_space_UMAP.png')

                # Scanpy-styled clusters plot (UMAP from latent)
                latent_ad = anndata.AnnData(
                    X=np.zeros((Z.shape[0], 0)),
                    obs=pd.DataFrame(index=np.arange(Z.shape[0])),
                )
                latent_ad.obsm['X_latent'] = Z
                latent_ad.obs['predicted'] = pd.Categorical(y_pred.astype(str))
                latent_ad.obs['ground_truth'] = pd.Categorical(gt.astype(str))
                sc.pp.neighbors(latent_ad, use_rep='X_latent')
                sc.tl.umap(latent_ad)

                axes_list = sc.pl.umap(
                    latent_ad,
                    color=['ground_truth', 'predicted'],
                    ncols=2,
                    size=20,
                    legend_loc='on data',
                    title=['Ground Truth', 'Model Assigned'],
                    palette='tab10',
                    show=False,
                )
                fig = axes_list[0].get_figure()
                clusters_png = outdir / 'clusters.png'
                fig.savefig(clusters_png, dpi=150)
                plt.close(fig)
                print('[SAVE]', clusters_png)

                # Heatmap
                plot_similarity_heatmap(Z, y_pred, out_path=outdir / 'latent_similarity.png')
                print('[SAVE]', outdir / 'latent_similarity.png')

                # Contrastive diagnostics
                if args.use_contrastive and diag is not None:
                    with open(outdir / 'contrastive_stats.txt', 'w') as f:
                        f.write(f"High threshold: {high_thresh:.4f}\n")
                        f.write(f"Low threshold: {low_thresh:.4f}\n")
                        f.write(f"Threshold method: {method}\n")
                        f.write(f"Mean pos similarity (mask-based): {diag[0]:.4f}\n")
                        f.write(f"Mean neg similarity (mask-based): {diag[1]:.4f}\n")
                        f.write(f"Temperature: {args.contrastive_temp}\n")
                        f.write(f"Contrastive weight: {args.contrastive_weight}\n")
                        f.write(f"Recon loss: {args.recon_loss}\n")
                    print('[SAVE]', outdir / 'contrastive_stats.txt')

                print(f'[DONE] Experiment {exp}/{rep} complete: {outdir}')

            except Exception as e:
                print(f"[ERROR] Failed to process {exp}/{rep}: {e}")
                import traceback
                traceback.print_exc()
                continue


if __name__ == '__main__':
    main()
