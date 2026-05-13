import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import pdist, squareform
import os
import json
from data_io import load_trajectory
# --- 配置参数 ---
SOCIAL_THRESHOLD = 2  # 定义社交距离（米）
AREA_SIZE = (30, 30)    # 场景大小 (world/run_t2.py 默认是 30x30 grid)
FPS = 60               # cfg.sim_fps in world_config.json
SAMPLE_EVERY_SEC = 0.33  # 采样间隔；annd 原值 20 帧 @ 60fps ≈ 0.33s

def calculate_pure_spatial_metrics(csv_path, label):
    df = load_trajectory(csv_path)
    frames = sorted(df['frame'].unique())
    step = max(1, int(round(SAMPLE_EVERY_SEC * FPS)))
    sample_frames = frames[::step]
    
    annd_history = []      # 平均最近邻距离历史
    clustering_coeff = []  # 空间聚类系数（推断社交紧密度）
    all_dists = []         # 所有点对距离

    for f in sample_frames:
        pos = df[df['frame'] == f][['x', 'y']].values
        if len(pos) < 2: continue
        
        # 计算距离矩阵
        dist_matrix = squareform(pdist(pos))
        all_dists.extend(pdist(pos))
        
        # 1. ANND (量化 Grouping 的最直接指标)
        np.fill_diagonal(dist_matrix, np.inf)
        nn_dists = dist_matrix.min(axis=1)
        annd_history.append(nn_dists.mean())
        
        # 2. 局部聚集度 (在社交距离内的邻居平均数)
        # 越高代表 Group 越大、越稳固
        neighbors_count = (dist_matrix < SOCIAL_THRESHOLD).sum(axis=1)
        clustering_coeff.append(neighbors_count.mean())

    # 3. 密度方差 (你之前那张图的逻辑，作为宏观指标)
    variances = []
    for f in sample_frames:
        pos = df[df['frame'] == f][['x', 'y']].values
        counts, _, _ = np.histogram2d(pos[:, 0], pos[:, 1], bins=10, 
                                     range=[[0, AREA_SIZE[0]], [0, AREA_SIZE[1]]])
        variances.append(np.var(counts))

    return {
        "Method": label,
        "Final ANND (m) ↓": np.mean(annd_history[-10:]), # 取最后一段的平均最近邻
        "Avg Neighbors ↑": np.mean(clustering_coeff),    # 平均社交邻居数
        "Max Variance ↑": np.max(variances),             # 峰值聚集强度
        "dist_list": all_dists
    }

def run(scenarios, *, out_dir="imgs", show=False):
    """Per-scenario + averaged ANND / social-neighbours / variance + KDE plot.

    Args:
        scenarios: list of world/run_t2.py log dirs (each contains
            ``trajectory.csv``). All entries are treated as the *same*
            method ("Ours") and averaged.
        out_dir: where to write the KDE plot.
        show: ``True`` to ``plt.show()`` (default off for CLI / run_all).

    Returns:
        ``{"rows": [...], "mean_annd": float, "mean_neighbors": float,
            "mean_variance": float}`` so a caller (e.g. ``run_all.py``)
        can print or aggregate.
    """
    os.makedirs(out_dir, exist_ok=True)

    per_scenario = []
    plot_data = []
    for d in scenarios:
        csv = os.path.join(d, "trajectory.csv")
        if not os.path.exists(csv):
            csv = os.path.join(d, "pos.csv")
        if not os.path.exists(csv):
            print(f"[annd] [skip] no trajectory in {d}")
            continue

        label = os.path.basename(os.path.normpath(d))
        res = calculate_pure_spatial_metrics(csv, label)
        per_scenario.append(res)
        for x in res["dist_list"]:
            plot_data.append({"Experiment": "Ours", "Distance": x})

    rows = [
        {
            "Scenario": r["Method"],
            "ANND (m) ↓": f"{r['Final ANND (m) ↓']:.2f}",
            "Avg Social Neighbors ↑": f"{r['Avg Neighbors ↑']:.2f}",
            "Spatial Variance (Peak) ↑": f"{r['Max Variance ↑']:.3f}",
        }
        for r in per_scenario
    ]

    if per_scenario:
        mean_annd = float(np.mean([r["Final ANND (m) ↓"] for r in per_scenario]))
        mean_neigh = float(np.mean([r["Avg Neighbors ↑"] for r in per_scenario]))
        mean_var = float(np.mean([r["Max Variance ↑"] for r in per_scenario]))
        rows.append({
            "Scenario": f"== AVG over {len(per_scenario)} scenarios ==",
            "ANND (m) ↓": f"{mean_annd:.2f}",
            "Avg Social Neighbors ↑": f"{mean_neigh:.2f}",
            "Spatial Variance (Peak) ↑": f"{mean_var:.3f}",
        })
    else:
        mean_annd = mean_neigh = mean_var = float("nan")

    print(pd.DataFrame(rows).to_string(index=False))

    # --- KDE of inter-agent distance (single Ours curve) ---
    df_plot = pd.DataFrame(plot_data)
    plt.figure(figsize=(6, 4), facecolor='white')

    if len(df_plot):
        sns.kdeplot(
            data=df_plot, x="Distance",
            fill=False, linewidth=2,
            common_norm=False, legend=False, label="Ours",
        )

    if not np.isnan(mean_annd):
        plt.annotate(
            f'Ours ANND: {mean_annd:.2f}m',
            xy=(mean_annd, 0.09),
            xytext=(mean_annd - 1.5, 0.105),
            arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=5),
        )

    plt.xlim(0, 5)
    plt.axvline(x=2.0, color='red', linestyle='--', linewidth=2,
                label='Social Threshold (2m)')
    plt.axvspan(1, 3, color='red', alpha=0.05)
    plt.xlabel("Inter-Agent Distance (m)", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.grid(axis='y', linestyle=':', alpha=0.5)
    plt.legend(title="", loc='upper right')

    out = os.path.join(out_dir, "smooth_line_distance_density_compare.png")
    plt.savefig(out, dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    plt.close()
    print(f"[annd] wrote {out}")

    return {
        "rows": rows,
        "mean_annd": mean_annd,
        "mean_neighbors": mean_neigh,
        "mean_variance": mean_var,
    }


if __name__ == "__main__":
    # 只算 Ours，多个场景取平均
    LOG_ROOT = "/home/liuyibo/myrepo/crowds-llm/crowds-SA/world/logs"
    SCENARIOS = [
        f"{LOG_ROOT}/run_t2_20260512_224428",
        f"{LOG_ROOT}/run_t2_20260512_182243",
        # 在这里再加你跑过的其它场景目录...
    ]
    # with open("expnames.json", "r") as f:
    #     SCENARIOS = json.load(f)["Ours"]
    run(SCENARIOS)
