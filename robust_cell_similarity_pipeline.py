import os
import re
import json
import argparse
from pathlib import Path
from typing import Optional, Tuple, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.manifold import MDS

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

try:
    from umap import UMAP
    HAS_UMAP = True
except Exception:
    HAS_UMAP = False


# Utilities
def parse_labels_from_cellnames(cell_names):
    """
    If names like 'cluster2_xxx', parse cluster id.
    Else parse alphabetic prefix (MA, MB, etc.). If neither, return zeros.
    """
    y = []
    for c in cell_names:
        s = str(c)
        if s.startswith("cluster"):
            # clusterK_...
            m = re.match(r"^cluster(\d+)", s)
            if m:
                y.append(int(m.group(1)))
                continue
        m2 = re.match(r"^([A-Za-z]+)", s)
        if m2:
            # map later
            y.append(m2.group(1))
        else:
            y.append("0")
    # normalize to int ids
    uniq = sorted(set(y))
    mp = {u: i for i, u in enumerate(uniq)}
    y_int = np.array([mp[v] for v in y], dtype=np.int32)
    return y_int, uniq


def rescale_to_unit_interval(S):
    S = np.asarray(S, dtype=np.float32)
    # If already [0,1], keep; else map [-1,1] -> [0,1]
    if S.min() < 0.0 - 1e-6 or S.max() > 1.0 + 1e-6:
        S = (S + 1.0) * 0.5
    return np.clip(S, 0.0, 1.0).astype(np.float32)


def offdiag_values(S):
    n = S.shape[0]
    return S[np.triu_indices(n, k=1)]


# IO for simulations / real data
def load_simulation_inputs(sim_path: str):
    """
    Simulation format:
      - true_cn_with_noise.tsv : bins x (coord cols + cell cols)
      - input_genotype.tsv     : cells x loci (0/1/3; 3 = missing)
    Returns:
      cna_X: (N,B) float32
      G: (N,L) int16
      cell_names: list[str]
      y_true: int labels (parsed from 'clusterK_')
    """
    sim_path = Path(sim_path)

    cna_file = sim_path / "true_cn_with_noise.tsv"
    snv_file = sim_path / "input_genotype.tsv"
    if not cna_file.exists() or not snv_file.exists():
        raise FileNotFoundError(f"Missing required files in {sim_path}")

    cna_df = pd.read_csv(cna_file, sep="\t")
    cell_names = cna_df.columns[3:].tolist()
    cna_X = cna_df[cell_names].T.values.astype(np.float32, copy=False)

    G = pd.read_csv(snv_file, sep="\t", header=None).values.astype(np.int16, copy=False)
    # ensure missing coded as 3
    G[G > 2] = 3

    # labels
    y_true, uniq = parse_labels_from_cellnames(cell_names)
    return cna_X, G, cell_names, y_true, uniq

# Similarity
def compute_cna_similarity(X_cna: np.ndarray) -> np.ndarray:
    """
    CNA similarity:
      - standardize each bin across cells
      - cosine similarity
      - rescale to [0,1]
    """
    X = X_cna.astype(np.float32, copy=False)
    X = StandardScaler(with_mean=True, with_std=True).fit_transform(X)
    S = cosine_similarity(X)
    return rescale_to_unit_interval(S)

# SNV locus filtering + weighted standardized cosine similarity
def compute_locus_stats_binary(G: np.ndarray):
    """
    G: int16 matrix with values {0,1,3} (3=missing)
    x=1 if G==1, x=0 if G==0, missing excluded

    Returns per-locus:
      obs_rate, miss_rate, p, maf
    """
    obs = (G != 3)
    x = (G == 1) & obs
    obs_cnt = obs.sum(axis=0).astype(np.float32)
    alt_cnt = x.sum(axis=0).astype(np.float32)
    N = float(G.shape[0])

    obs_rate = obs_cnt / max(1.0, N)
    miss_rate = 1.0 - obs_rate

    p = np.zeros_like(obs_rate, dtype=np.float32)
    ok = obs_cnt > 0
    p[ok] = alt_cnt[ok] / obs_cnt[ok]

    maf = np.minimum(p, 1.0 - p)
    return obs_rate, miss_rate, p, maf


def filter_loci(
    G: np.ndarray,
    maf_min: float,
    maf_max: float,
    min_obs_rate: float,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """
    Keep loci by maf window; apply observed-rate threshold only if missing exists.
    """
    obs_rate, miss_rate, p, maf = compute_locus_stats_binary(G)
    has_missing = bool((G == 3).any())

    keep = (maf >= maf_min) & (maf <= maf_max)
    if has_missing:
        keep = keep & (obs_rate >= min_obs_rate)

    idx = np.where(keep)[0].astype(np.int32)
    if idx.size == 0:
        # fallback: keep top variable loci
        idx = np.argsort(-maf)[:min(200, G.shape[1])].astype(np.int32)

    stats = {"obs_rate": obs_rate, "miss_rate": miss_rate, "p": p, "maf": maf, "keep_idx": idx}
    return G[:, idx], idx, stats


def masked_weighted_standardized_cosine(
    G: np.ndarray,
    eps: float = 1e-6,
    w_max: float = 10.0,
    block: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    SNV similarity (paper default):

    Let x_{iℓ} in {0,1} be mutation indicator; missing excluded by mask.
    p_ℓ is allele frequency among observed.
    z_{iℓ} = (x_{iℓ} - p_ℓ) / sqrt(p_ℓ(1-p_ℓ)+eps), with z=0 for missing.
    w_ℓ = clip( (1 / sqrt(p_ℓ(1-p_ℓ)+eps)) * (1 - miss_rate_ℓ), 0, w_max )

    Weighted cosine on z, masking missing via z=0.
    Cosine in [-1,1] -> rescaled to [0,1].

    Returns:
      S_snv (N,N), w (L,), p (L,), miss_rate (L,), shared_counts (N,N)
    """
    G = np.asarray(G, dtype=np.int16)
    N, L = G.shape
    obs = (G != 3)
    x = ((G == 1) & obs).astype(np.float32)  # 0/1 with mask

    # p among observed
    obs_cnt = obs.sum(axis=0).astype(np.float32)
    alt_cnt = x.sum(axis=0).astype(np.float32)
    p = np.zeros(L, dtype=np.float32)
    ok = obs_cnt > 0
    p[ok] = alt_cnt[ok] / obs_cnt[ok]

    var = p * (1.0 - p)
    std = np.sqrt(var + eps).astype(np.float32)

    miss_rate = 1.0 - (obs_cnt / max(1.0, float(N)))
    w = (1.0 / np.sqrt(var + eps)) * (1.0 - miss_rate)
    w = np.clip(w, 0.0, float(w_max)).astype(np.float32)

    # standardized z, mask missing -> 0
    z = (x - p[None, :]) / std[None, :]
    z *= obs.astype(np.float32)

    # apply sqrt(w) so dot products incorporate weights
    sw = np.sqrt(w + 1e-12).astype(np.float32)
    z_w = z * sw[None, :]

    norms = np.sqrt((z_w * z_w).sum(axis=1) + 1e-12).astype(np.float32)

    # shared counts for fusion diagnostics / tau_min constraints
    obs_u8 = obs.astype(np.uint8)
    shared_counts = np.zeros((N, N), dtype=np.int32)
    for i0 in range(0, N, block):
        i1 = min(N, i0 + block)
        Ai = obs_u8[i0:i1]
        for j0 in range(i0, N, block):
            j1 = min(N, j0 + block)
            Aj = obs_u8[j0:j1]
            sc = (Ai @ Aj.T).astype(np.int32)
            shared_counts[i0:i1, j0:j1] = sc
            if j0 != i0:
                shared_counts[j0:j1, i0:i1] = sc.T

    # similarity
    S = np.eye(N, dtype=np.float32)
    for i0 in range(0, N, block):
        i1 = min(N, i0 + block)
        Zi = z_w[i0:i1]
        ni = norms[i0:i1]
        for j0 in range(i0, N, block):
            j1 = min(N, j0 + block)
            Zj = z_w[j0:j1]
            nj = norms[j0:j1]
            dot = Zi @ Zj.T
            denom = (ni[:, None] * nj[None, :]) + 1e-12
            cos = dot / denom
            s01 = np.clip((cos + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
            S[i0:i1, j0:j1] = s01
            if j0 != i0:
                S[j0:j1, i0:i1] = s01.T

    np.fill_diagonal(S, 1.0)
    return S, w, p, miss_rate.astype(np.float32), shared_counts


def confidence_shrinkage(S: np.ndarray, shared_counts: np.ndarray, tau: int, mu: float):
    """
    Optional shrinkage:
      c_ij = min(1, shared/tau)
      S <- c*S + (1-c)*mu
    """
    c = np.minimum(1.0, shared_counts.astype(np.float32) / float(max(1, tau)))
    S2 = c * S + (1.0 - c) * float(mu)
    np.fill_diagonal(S2, 1.0)
    return S2.astype(np.float32), c.astype(np.float32)

# Fusion
def fuse_pairwise(S_cna, S_snv, shared_counts, L_used, k, w_min, w_max):
    """
    w_snv_ij = clip( m/(m+k), w_min, w_max ), m = shared_counts/L_used
    """
    m = shared_counts.astype(np.float32) / float(max(1, L_used))
    w_snv = m / (m + float(k) + 1e-8)
    w_snv = np.clip(w_snv, float(w_min), float(w_max)).astype(np.float32)
    S = w_snv * S_snv + (1.0 - w_snv) * S_cna
    np.fill_diagonal(S, 1.0)
    return S.astype(np.float32), w_snv

# Pair mining
def fit_thresholds_gmm(S: np.ndarray, seed: int, fallback_q=(0.95, 0.05)):
    off = offdiag_values(S).astype(np.float32)
    if off.size < 50:
        return float(np.quantile(off, fallback_q[0])), float(np.quantile(off, fallback_q[1])), {"method": "quantile_fallback"}

    X = off.reshape(-1, 1)
    try:
        gmm = GaussianMixture(n_components=2, random_state=seed, reg_covar=1e-6)
        gmm.fit(X)
        means = gmm.means_.ravel()
        stds = np.sqrt(gmm.covariances_.ravel())

        lo_k = int(np.argmin(means))
        hi_k = int(np.argmax(means))

        mean_lo, std_lo = float(means[lo_k]), float(stds[lo_k])
        mean_hi, std_hi = float(means[hi_k]), float(stds[hi_k])

        high_thr = float(np.clip(mean_hi - 1.0 * std_hi, 0.0, 1.0))
        low_thr = float(np.clip(mean_lo + 1.0 * std_lo, 0.0, 1.0))

        if high_thr <= low_thr + 1e-3:
            raise RuntimeError("GMM thresholds overlap")

        info = {"method": "gmm2", "mean_lo": mean_lo, "std_lo": std_lo, "mean_hi": mean_hi, "std_hi": std_hi,
                "high_thr": high_thr, "low_thr": low_thr}
        return high_thr, low_thr, info
    except Exception as e:
        hi = float(np.quantile(off, fallback_q[0]))
        lo = float(np.quantile(off, fallback_q[1]))
        return hi, lo, {"method": "quantile_fallback", "error": str(e)}


def mine_pairs_topk_bottomk(
    S: np.ndarray,
    shared_counts: Optional[np.ndarray],
    tau_min: int,
    k_pos: int,
    k_neg: int,
):
    """
    For each i, candidates are j != i with (shared>=tau_min) if shared_counts is provided.
    pos: top-k_pos by similarity
    neg: bottom-k_neg by similarity
    Returns unique undirected pairs (i<j).
    """
    N = S.shape[0]
    pos_set, neg_set = set(), set()

    for i in range(N):
        cand = np.arange(N, dtype=np.int32)
        cand = cand[cand != i]
        if shared_counts is not None:
            cand = cand[shared_counts[i, cand] >= int(tau_min)]
        if cand.size == 0:
            continue

        v = S[i, cand]
        # top-k positives
        tp = min(int(k_pos), int(cand.size))
        tn = min(int(k_neg), int(cand.size))

        top_idx = np.argpartition(-v, kth=tp - 1)[:tp]
        bot_idx = np.argpartition(v, kth=tn - 1)[:tn]

        top = cand[top_idx[np.argsort(-v[top_idx])]]
        bot = cand[bot_idx[np.argsort(v[bot_idx])]]

        for j in top:
            a, b = (i, int(j)) if i < int(j) else (int(j), i)
            pos_set.add((a, b))
        for j in bot:
            a, b = (i, int(j)) if i < int(j) else (int(j), i)
            neg_set.add((a, b))

    pos = np.array(sorted(pos_set), dtype=np.int32) if pos_set else np.zeros((0, 2), dtype=np.int32)
    neg = np.array(sorted(neg_set), dtype=np.int32) if neg_set else np.zeros((0, 2), dtype=np.int32)
    return pos, neg


# Validation
def hierarchical_cluster_labels(D: np.ndarray, K: int, method: str = "average"):
    condensed = squareform(D, checks=True)
    Z = linkage(condensed, method=method)
    y = fcluster(Z, t=K, criterion="maxclust").astype(np.int32) - 1
    return y


def compute_validation(S: np.ndarray, y_true: Optional[np.ndarray]):
    D = 1.0 - S
    D = np.clip((D + D.T) * 0.5, 0.0, 1.0)
    np.fill_diagonal(D, 0.0)

    out = {
        "S_offdiag_mean": float(offdiag_values(S).mean()) if S.shape[0] > 1 else 0.0,
        "S_offdiag_std": float(offdiag_values(S).std(ddof=1)) if offdiag_values(S).size > 1 else 0.0,
        "S_min": float(S.min()),
        "S_max": float(S.max()),
    }

    if y_true is None:
        return out, D, None

    K = int(len(np.unique(y_true)))
    y_pred = hierarchical_cluster_labels(D, K, method="average")
    out["ari_hclust"] = float(adjusted_rand_score(y_true, y_pred))

    # silhouette computed on D, but needs labels
    try:
        out["silhouette"] = float(silhouette_score(D, y_true, metric="precomputed"))
    except Exception:
        out["silhouette"] = 0.0

    # within/between separation
    iu, ju = np.triu_indices(S.shape[0], k=1)
    same = (y_true[iu] == y_true[ju])
    within = S[iu, ju][same]
    between = S[iu, ju][~same]
    out["within_mean"] = float(within.mean()) if within.size else 0.0
    out["between_mean"] = float(between.mean()) if between.size else 0.0
    out["separation"] = float(out["within_mean"] - out["between_mean"])
    return out, D, y_pred


def plot_heatmap(S, order, outpath, title):
    M = S[order][:, order]
    plt.figure(figsize=(7.5, 6.5))
    plt.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    plt.colorbar(label="Similarity")
    plt.title(title)
    plt.xticks([]); plt.yticks([])
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_within_between(S, y_true, outpath, title):
    iu, ju = np.triu_indices(S.shape[0], k=1)
    same = (y_true[iu] == y_true[ju])
    within = S[iu, ju][same]
    between = S[iu, ju][~same]
    bins = np.linspace(0, 1, 51)
    plt.figure(figsize=(8, 4))
    plt.hist(within, bins=bins, alpha=0.6, density=True, label=f"within (mean={within.mean():.3f})")
    plt.hist(between, bins=bins, alpha=0.6, density=True, label=f"between (mean={between.mean():.3f})")
    plt.title(title)
    plt.xlabel("Similarity"); plt.ylabel("Density")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_embedding(D, y_color, outpath, title, method="mds", seed=0):
    if method == "mds":
        emb = MDS(n_components=2, dissimilarity="precomputed", random_state=seed, normalized_stress="auto")
        Z = emb.fit_transform(D)
    elif method == "umap":
        if not HAS_UMAP:
            return
        Z = UMAP(n_components=2, metric="precomputed", random_state=seed).fit_transform(D)
    else:
        raise ValueError("unknown embedding method")

    plt.figure(figsize=(6, 5))
    plt.scatter(Z[:, 0], Z[:, 1], c=y_color, s=10, cmap="tab10")
    plt.title(title)
    plt.xticks([]); plt.yticks([])
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--sim_path", type=str, required=True,
                    help="Path containing true_cn_with_noise.tsv and input_genotype.tsv")
    ap.add_argument("--tag", type=str, default="run1",
                    help="Output tag name under outdir")
    ap.add_argument("--modality", type=str, default="fused", choices=["snv", "cna", "fused"])

    # SNV
    ap.add_argument("--maf_min", type=float, default=0.05)
    ap.add_argument("--maf_max", type=float, default=0.45)
    ap.add_argument("--min_obs_rate", type=float, default=0.90)
    ap.add_argument("--snv_eps", type=float, default=1e-6)
    ap.add_argument("--snv_w_max", type=float, default=10.0)
    ap.add_argument("--snv_block", type=int, default=256)
    ap.add_argument("--snv_shrink", action="store_true",
                    help="Apply confidence shrinkage for low shared-support pairs")
    ap.add_argument("--tau", type=int, default=800,
                    help="Shared support scale for shrinkage c_ij=min(1,|Omega_ij|/tau)")
    ap.add_argument("--mu", type=float, default=0.5,
                    help="Neutral baseline similarity for shrinkage")

    # Fusion hyperparams
    ap.add_argument("--k", type=float, default=0.08,
                    help="Fusion support hyperparam in w_snv=m/(m+k)")
    ap.add_argument("--w_min", type=float, default=0.10)
    ap.add_argument("--w_max", type=float, default=0.90)

    # Pair mining
    ap.add_argument("--pair_mining", type=str, default="gmm", choices=["gmm", "topk"])
    ap.add_argument("--k_pos", type=int, default=10)
    ap.add_argument("--k_neg", type=int, default=10)
    ap.add_argument("--tau_min", type=int, default=500,
                    help="Min shared SNV loci required for candidate pairs (only relevant when SNV computed)")
    ap.add_argument("--seed", type=int, default=0)

    # Validation / plots
    ap.add_argument("--outdir", type=str, required=True)
    ap.add_argument("--make_plots", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.outdir)
    res_dir = out_root / "results" / args.tag
    pair_dir = out_root / "contrastive_pairs" / args.tag
    plot_dir = out_root / "plots" / args.tag
    res_dir.mkdir(parents=True, exist_ok=True)
    pair_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    X_cna, G_raw, cell_names, y_true, y_names = load_simulation_inputs(args.sim_path)
    N, L = G_raw.shape

    # Save metadata
    meta = pd.DataFrame({"cell_name": list(map(str, cell_names)), "y_true": y_true.astype(np.int32)})
    meta.to_csv(res_dir / "cell_metadata.tsv", sep="\t", index=False)

    S_cna = None
    if args.modality in ["cna", "fused"]:
        S_cna = compute_cna_similarity(X_cna)
        np.save(res_dir / "cna_similarity.npy", S_cna)
    S_snv = None
    shared_counts = None
    w_locus = None
    locus_stats_df = None

    if args.modality in ["snv", "fused"]:
        Gf, idx, stats = filter_loci(G_raw, args.maf_min, args.maf_max, args.min_obs_rate)
        S_snv, w_locus, p, miss_rate_l, shared_counts = masked_weighted_standardized_cosine(
            Gf, eps=args.snv_eps, w_max=args.snv_w_max, block=args.snv_block
        )

        confidence = None
        if args.snv_shrink:
            S_snv, confidence = confidence_shrinkage(S_snv, shared_counts, tau=args.tau, mu=args.mu)
            np.save(res_dir / "snv_confidence.npy", confidence)

        np.save(res_dir / "snv_similarity.npy", S_snv)
        np.save(res_dir / "snv_shared_counts.npy", shared_counts)

        # locus stats table
        obs_rate, miss_rate, p_all, maf = compute_locus_stats_binary(Gf)
        locus_stats_df = pd.DataFrame({
            "locus_idx": idx,
            "obs_rate": obs_rate,
            "miss_rate": miss_rate,
            "p": p_all,
            "maf": maf,
            "w": w_locus[:len(idx)],
        })
        locus_stats_df.to_csv(res_dir / "locus_stats.tsv", sep="\t", index=False)

        L_used = int(Gf.shape[1])
    else:
        L_used = 0

    # Combine based on modality
    if args.modality == "snv":
        S = S_snv
    elif args.modality == "cna":
        S = S_cna
    else:
        if S_cna is None or S_snv is None or shared_counts is None:
            raise RuntimeError("fused requires both SNV and CNA computed")
        S, w_snv = fuse_pairwise(S_cna, S_snv, shared_counts, L_used, args.k, args.w_min, args.w_max)
        np.save(res_dir / "w_snv.npy", w_snv)
        np.save(res_dir / "similarity.npy", S)
    if args.modality != "fused":
        np.save(res_dir / "similarity.npy", S)

    # Validation
    val, D, y_pred = compute_validation(S, y_true)
    val["modality"] = args.modality
    val["N"] = int(N)
    val["L_raw"] = int(L)
    val["L_used"] = int(L_used)
    if args.modality in ["snv", "fused"]:
        triu = np.triu_indices(N, k=1)
        scv = shared_counts[triu]
        val["shared_counts"] = {
            "mean": float(scv.mean()) if scv.size else 0.0,
            "p10": float(np.percentile(scv, 10)) if scv.size else 0.0,
            "p50": float(np.percentile(scv, 50)) if scv.size else 0.0,
            "p90": float(np.percentile(scv, 90)) if scv.size else 0.0,
            "pct_below_tau_min": float((scv < args.tau_min).mean()) if scv.size else 1.0,
        }

    # Pair mining
    if args.pair_mining == "gmm":
        hi, lo, thr_info = fit_thresholds_gmm(S, seed=args.seed)
        pos, neg = mine_pairs_topk_bottomk(
            S, shared_counts if args.modality in ["snv", "fused"] else None,
            tau_min=args.tau_min, k_pos=args.k_pos, k_neg=args.k_neg
        )
    else:
        thr_info = {"method": "topk_only"}
        pos, neg = mine_pairs_topk_bottomk(
            S, shared_counts if args.modality in ["snv", "fused"] else None,
            tau_min=args.tau_min, k_pos=args.k_pos, k_neg=args.k_neg
        )
        if pos.size:
            hi = float(np.percentile(S[pos[:, 0], pos[:, 1]], 10))
        else:
            hi = 0.9
        if neg.size:
            lo = float(np.percentile(S[neg[:, 0], neg[:, 1]], 90))
        else:
            lo = 0.1

    # Save pairs
    np.savez_compressed(
        pair_dir / "extracted_pairs.npz",
        positive_pairs=pos.astype(np.int32),
        negative_pairs=neg.astype(np.int32),
        neutral_pairs=np.zeros((0, 2), dtype=np.int32),
        high_threshold=np.array(hi, dtype=np.float32),
        low_threshold=np.array(lo, dtype=np.float32),
        method=np.array(args.pair_mining, dtype=object),
        tau_min=np.array(args.tau_min, dtype=np.int32),
        k_pos=np.array(args.k_pos, dtype=np.int32),
        k_neg=np.array(args.k_neg, dtype=np.int32),
        fusion_k=np.array(args.k, dtype=np.float32),
        w_min=np.array(args.w_min, dtype=np.float32),
        w_max=np.array(args.w_max, dtype=np.float32),
    )

    val["pair_mining"] = {
        "method": args.pair_mining,
        "high_threshold": float(hi),
        "low_threshold": float(lo),
        "k_pos": int(args.k_pos),
        "k_neg": int(args.k_neg),
        "tau_min": int(args.tau_min),
        "n_pos_pairs": int(pos.shape[0]),
        "n_neg_pairs": int(neg.shape[0]),
        "thr_info": thr_info,
    }

    with open(res_dir / "validation.json", "w") as f:
        json.dump(val, f, indent=2)

    # Plots
    if args.make_plots:
        order_true = np.argsort(y_true)
        plot_heatmap(S, order_true, plot_dir / "heatmap_true.png", f"Similarity sorted by true (mod={args.modality})")

        if y_pred is not None:
            order_pred = np.argsort(y_pred)
            plot_heatmap(S, order_pred, plot_dir / "heatmap_pred.png", f"Similarity sorted by pred (ARI={val.get('ari_hclust',0):.3f})")

        plot_within_between(S, y_true, plot_dir / "dist_within_between.png", "Within vs Between similarity")

        # distance embeddings
        plot_embedding(D, y_true, plot_dir / "embedding_mds.png", "MDS on D=1-S (colored by true)", method="mds", seed=args.seed)
        if HAS_UMAP:
            plot_embedding(D, y_true, plot_dir / "embedding_umap.png", "UMAP on D=1-S (colored by true)", method="umap", seed=args.seed)

    print(f"[SAVE] {res_dir}")
    print(f"[SAVE] {pair_dir / 'extracted_pairs.npz'}")
    if args.make_plots:
        print(f"[SAVE] {plot_dir}")


if __name__ == "__main__":
    main()
