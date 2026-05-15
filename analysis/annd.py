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


def _as_groups(scenarios):
    """``list[str]`` -> ``{"Ours": ...}``; ``dict[str, list[str]]`` unchanged."""
    if isinstance(scenarios, dict):
        return dict(scenarios)
    return {"Ours": list(scenarios)}


def run(scenarios, *, out_dir="imgs", show=False):
    """Per-scenario + averaged ANND / social-neighbours / variance + KDE plot.

    Args:
        scenarios: list of log dirs (all pooled as ``Ours``), or
            ``dict[condition_label, list[log_dir]]`` for overlaid KDE curves
            and per-condition averages (e.g. full vs no-info vs no-dialog).
        out_dir: where to write the KDE plot.
        show: ``True`` to ``plt.show()`` (default off for CLI / run_all).

    Returns:
        Single-group: ``{"rows", "mean_annd", "mean_neighbors", "mean_variance"}``.
        Multi-group: adds ``"by_condition"`` mapping each label to the same
        scalar keys, and ``rows`` lists all scenarios with a ``Condition`` column.
    """
    os.makedirs(out_dir, exist_ok=True)
    groups = _as_groups(scenarios)
    multi = len(groups) > 1

    per_scenario = []
    plot_data = []
    by_condition = {}

    for condition, dirs in groups.items():
        cond_rows = []
        for d in dirs:
            csv = os.path.join(d, "trajectory.csv")
            if not os.path.exists(csv):
                csv = os.path.join(d, "pos.csv")
            if not os.path.exists(csv):
                print(f"[annd] [skip] no trajectory in {d}")
                continue

            scen = os.path.basename(os.path.normpath(d))
            res = calculate_pure_spatial_metrics(csv, scen)
            res["_condition"] = condition
            per_scenario.append(res)
            cond_rows.append(res)
            for x in res["dist_list"]:
                plot_data.append({"Experiment": condition, "Distance": x})

        if cond_rows:
            ma = float(np.mean([r["Final ANND (m) ↓"] for r in cond_rows]))
            mn = float(np.mean([r["Avg Neighbors ↑"] for r in cond_rows]))
            mv = float(np.mean([r["Max Variance ↑"] for r in cond_rows]))
            by_condition[condition] = {
                "mean_annd": ma,
                "mean_neighbors": mn,
                "mean_variance": mv,
                "n_scenarios": len(cond_rows),
            }

    base_cols = {
        "Scenario": lambda r: r["Method"],
        "ANND (m) ↓": lambda r: f"{r['Final ANND (m) ↓']:.2f}",
        "Avg Social Neighbors ↑": lambda r: f"{r['Avg Neighbors ↑']:.2f}",
        "Spatial Variance (Peak) ↑": lambda r: f"{r['Max Variance ↑']:.3f}",
    }
    rows = []
    for r in per_scenario:
        row = {k: fn(r) for k, fn in base_cols.items()}
        if multi:
            row = {"Condition": r["_condition"], **row}
        rows.append(row)

    if per_scenario:
        if multi:
            for cond, stats in by_condition.items():
                rows.append({
                    "Condition": cond,
                    "Scenario": f"== AVG over {stats['n_scenarios']} scenarios ==",
                    "ANND (m) ↓": f"{stats['mean_annd']:.2f}",
                    "Avg Social Neighbors ↑": f"{stats['mean_neighbors']:.2f}",
                    "Spatial Variance (Peak) ↑": f"{stats['mean_variance']:.3f}",
                })
            mean_annd = float(np.mean([s["mean_annd"] for s in by_condition.values()]))
            mean_neigh = float(
                np.mean([s["mean_neighbors"] for s in by_condition.values()])
            )
            mean_var = float(np.mean([s["mean_variance"] for s in by_condition.values()]))
        else:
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

    # --- KDE of inter-agent distance ---
    df_plot = pd.DataFrame(plot_data)
    plt.figure(figsize=(7, 4.2), facecolor="white")

    ax = plt.gca()
    if len(df_plot):
        if multi:
            sns.kdeplot(
                data=df_plot,
                x="Distance",
                hue="Experiment",
                fill=False,
                linewidth=2,
                common_norm=False,
                legend=True,
            )
        else:
            sns.kdeplot(
                data=df_plot,
                x="Distance",
                fill=False,
                linewidth=2,
                common_norm=False,
                label="Ours",
            )

    if not multi and per_scenario and not np.isnan(mean_annd):
        plt.annotate(
            f"Ours ANND: {mean_annd:.2f}m",
            xy=(mean_annd, 0.09),
            xytext=(mean_annd - 1.5, 0.105),
            arrowprops=dict(
                facecolor="black", shrink=0.05, width=1, headwidth=5
            ),
        )

    plt.xlim(0, 5)
    thr = plt.axvline(
        x=2.0,
        color="red",
        linestyle="--",
        linewidth=2,
        label="Social threshold (2 m)",
    )
    plt.axvspan(1, 3, color="red", alpha=0.05, label="_nolegend_")
    plt.xlabel("Inter-Agent Distance (m)", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.grid(axis="y", linestyle=":", alpha=0.5)

    # Seaborn ``hue`` puts entries only on the axes Legend object, not in
    # ``get_legend_handles_labels()``; merge those with the threshold line.
    leg_old = ax.get_legend()
    if leg_old is not None:
        try:
            kde_hs = list(leg_old.legend_handles)
        except AttributeError:
            kde_hs = list(leg_old.legendHandles)
        kde_ls = [t.get_text() for t in leg_old.get_texts()]
        leg_old.remove()
        ax.legend(
            kde_hs + [thr],
            kde_ls + ["Social threshold (2 m)"],
            loc="upper right",
            frameon=True,
            framealpha=0.95,
            title=None,
        )
    else:
        h, lab = ax.get_legend_handles_labels()
        ax.legend(
            h,
            lab,
            loc="upper right",
            frameon=True,
            framealpha=0.95,
            title=None,
        )

    out = os.path.join(out_dir, "smooth_line_distance_density_compare.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()
    print(f"[annd] wrote {out}")

    ret = {
        "rows": rows,
        "mean_annd": mean_annd,
        "mean_neighbors": mean_neigh,
        "mean_variance": mean_var,
    }
    if multi:
        ret["by_condition"] = by_condition
    return ret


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
