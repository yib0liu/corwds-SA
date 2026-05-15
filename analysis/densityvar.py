import pandas as pd
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import pdist
import json
import os
from data_io import load_trajectory, find_trajectory_csv

def get_density_variance(df, area_size=(30, 30), bins=10):
    variances = []
    frames = sorted(df['frame'].unique())
    for f in frames:
        pos = df[df['frame'] == f][['x', 'y']].values
        counts, _, _ = np.histogram2d(pos[:, 0], pos[:, 1], bins=bins, 
                                     range=[[0, area_size[0]], [0, area_size[1]]])
        variances.append(np.var(counts))
    return np.array(variances)

# def get_density_variance(df, area_size=(20, 20), bins=15):
#     vmr_list = []
#     frames = sorted(df['frame'].unique())
#     for f in frames:
#         pos = df[df['frame'] == f][['x', 'y']].values
#         counts, _, _ = np.histogram2d(pos[:, 0], pos[:, 1], bins=bins, 
#                                      range=[[0, area_size[0]], [0, area_size[1]]])
        
#         mean_val = np.mean(counts)
#         var_val = np.var(counts)
        
#         # 计算 VMR (Index of Dispersion)
#         # 如果均值为0(没智能体), 则设为1(随机)
#         vmr = var_val / mean_val if mean_val > 0 else 1.0
#         vmr_list.append(vmr)
        
#     return np.array(vmr_list)

def get_gr_evolution(df, area_size=(30, 30), r_max=10, sample_step=20):
    rho = df['id'].nunique() / (area_size[0] * area_size[1])
    # 稍微细化步长以获得更平滑的图表
    r_bins = np.arange(0, r_max, 2) 
    r_centers = (r_bins[:-1] + r_bins[1:]) / 2
    dr = r_bins[1] - r_bins[0]
    
    gr_history = []
    frames = sorted(df['frame'].unique())[::sample_step]
    
    for f in frames:
        pos = df[df['frame'] == f][['x', 'y']].values
        if len(pos) < 2:
            gr_history.append(np.zeros_like(r_centers))
            continue
        dists = pdist(pos)
        counts, _ = np.histogram(dists, bins=r_bins)
        # 标准 g(r) 归一化公式
        gr = (counts * 2) / (len(pos) * rho * 2 * np.pi * r_centers * dr)
        gr_history.append(gr)
    return frames, r_centers, np.array(gr_history).T

def plot_density_comparison(all_results, savefp, *, show=False):
    """
    all_results: 一个字典，key是实验名(ab1, ab2..), value是 get_density_variance 返回的数组
    """
    plt.figure(figsize=(7, 4))
    for label, variances in all_results.items():
        # 使用滑动窗口平滑曲线，使趋势更清晰
        smooth_var = pd.Series(variances).rolling(window=500).mean()
        plt.plot(smooth_var, label=f"{label}")

    plt.xlabel("Frame")
    plt.ylabel("Density Variance")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(savefp, dpi=300)
    if show:
        plt.show()
    plt.close()
    
# def plot_gr_heatmap(frames, r_centers, gr_matrix, exp_name, savefp):
#     plt.figure(figsize=(12, 2))
#     # 使用 seaborn 绘制热力图
#     sns.heatmap(gr_matrix, 
#                 xticklabels=100, # 每 5 个采样点显示一个标签
#                 yticklabels=np.round(r_centers, 2), 
#                 cmap='YlGnBu_r', 
#                 cbar_kws={'label': 'g(r) Value'})
    
#     # plt.title(f"Spatial Structure Evolution - {exp_name}")
#     plt.xlabel("Sampled Frames")
#     plt.ylabel("Distance (r)")
#     plt.savefig(savefp, dpi=300)
#     plt.show()

def plot_gr_heatmap(frames, r_centers, gr_matrix, exp_name, savefp):
    plt.figure(figsize=(9,2), facecolor='white')
    
    # 1. 绘制热力图
    # cbar_kws 设置 colorbar 范围 0-10
    ax = sns.heatmap(gr_matrix, 
                    xticklabels=False, # 手动控制，先关掉
                    yticklabels=False, # 手动控制，先关掉
                    cmap='viridis', 
                    vmin=0, vmax=10,
                    cbar = False,
                    # cbar_kws={'label': 'g(r) Value'}
                    )
    
    # --- 解决 Y 轴显示 0, 2, 4, 6, 8 ---
    num_rows = gr_matrix.shape[0] # 矩阵的行数
    # 设置 5 个刻度位置，从底部(0)到顶部(num_rows)
    ax.set_yticks(np.linspace(0, num_rows, 5))
    ax.set_yticklabels(['0', '2', '4', '6', '8'])
    
    # 关键：heatmap默认 0 在顶部，需要反转让 0 在坐标轴底端
    ax.invert_yaxis()

    # --- 解决 X 轴每 100 帧显示一个刻度 ---
    # 确保 xticks 是整数索引，解决 TypeError
    sample_step = 20 # 对应你数据生成的步长
    tick_interval = 500
    
    # 计算每 100 帧对应的索引位置 (100/20 = 5)
    # 使用 int() 强制转换为整数索引
    idx_step = tick_interval // sample_step
    xticks_idx = np.arange(0, len(frames), idx_step).astype(int)
    
    # 提取对应的帧数值
    xtick_labels = [int(frames[i])-1 for i in xticks_idx]
    
    ax.set_xticks(xticks_idx)
    ax.set_xticklabels(xtick_labels, rotation=0)

    # 完善标签
    # plt.xlabel("Frames", fontsize=10)
    plt.ylabel("Distance (r)", fontsize=10)
    # plt.title(f"Spatial Structure: {exp_name}", fontsize=12)

    plt.savefig(savefp, dpi=300, bbox_inches='tight')
    plt.show()

def _pad_stack(seqs, fill=np.nan):
    """Stack 1D sequences of varying length into a 2D array, NaN-padded."""
    L = max(len(s) for s in seqs)
    out = np.full((len(seqs), L), fill, dtype=np.float64)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = s
    return out


def _as_groups(scenarios):
    """``list[str]`` -> single key ``Ours``; ``dict[str, list[str]]`` unchanged."""
    if isinstance(scenarios, dict):
        return dict(scenarios)
    return {"Ours": list(scenarios)}


def run(scenarios, *, out_dir="imgs2", show=False):
    """Density-variance curves on one figure (one series per group).

    Args:
        scenarios: list of log dirs (all averaged as ``Ours``), or
            ``dict[label, list[log_dir]]`` for overlaid curves (e.g. full vs
            no-info vs no-dialog).
        out_dir: where to write the variance plot.
        show: pass through to ``plot_density_comparison``.

    Returns:
        For a single group: ``{"mean_variance_series", "mean_gr", ...}``.
        For multiple groups: ``{"by_label": {label: {...}}, ...}``.
    """
    os.makedirs(out_dir, exist_ok=True)
    groups = _as_groups(scenarios)
    raw: dict[str, dict] = {}

    for label, dirs in groups.items():
        per_var, per_gr = [], []
        for d in dirs:
            try:
                df_exp = load_trajectory(find_trajectory_csv(d))
            except FileNotFoundError as ex:
                print(f"[densityvar] [skip] {ex}")
                continue
            per_var.append(get_density_variance(df_exp))
            per_gr.append(get_gr_evolution(df_exp))

        if not per_var:
            print(f"[densityvar] [{label}] no usable trajectory.csv")
            continue

        raw[label] = {"per_var": per_var, "per_gr": per_gr}

    if not raw:
        print("[densityvar] no scenarios with usable trajectory.csv")
        return None

    # Truncate every per-scenario series to the GLOBAL shortest length so
    # that all condition curves are directly comparable on the same x-axis.
    T_var = min(min(len(v) for v in r["per_var"]) for r in raw.values())
    T_gr = min(min(g.shape[1] for _, _, g in r["per_gr"]) for r in raw.values())
    print(f"[densityvar] truncating to T_var={T_var} (variance), T_gr={T_gr} (g(r))")

    all_var_for_plot: dict[str, np.ndarray] = {}
    by_label: dict[str, dict] = {}
    for label, r in raw.items():
        var_stack = np.stack([v[:T_var] for v in r["per_var"]], axis=0)
        mean_var = var_stack.mean(axis=0)
        gr_stack = np.stack([g[:, :T_gr] for _, _, g in r["per_gr"]], axis=0)
        mean_gr = gr_stack.mean(axis=0)
        shared_frames = r["per_gr"][0][0][:T_gr]
        r_centers = r["per_gr"][0][1]

        n = len(r["per_var"])
        all_var_for_plot[f"{label} (avg of {n})" if n != 1 else label] = mean_var
        by_label[label] = {
            "mean_variance_series": mean_var,
            "mean_gr": mean_gr,
            "r_centers": r_centers,
            "shared_frames": shared_frames,
            "n_scenarios": n,
        }

    multi = len(by_label) > 1
    out = os.path.join(
        out_dir,
        "density_variance_compare.png" if multi else "density_variance_ours_avg.png",
    )
    plot_density_comparison(all_var_for_plot, out, show=show)
    print(f"[densityvar] wrote {out}")

    if len(by_label) == 1:
        only = next(iter(by_label.values()))
        return only
    return {"by_label": by_label}


if __name__ == "__main__":
    LOG_ROOT = "/home/liuyibo/myrepo/crowds-llm/crowds-SA/world/logs"
    # 只算 Ours，多个场景取平均
    SCENARIOS = [
        f"{LOG_ROOT}/run_t2_20260512_224428",
        f"{LOG_ROOT}/run_t2_20260512_182243",
        # 在这里再加你跑过的其它场景目录...
    ]
    # with open("expnames.json", "r") as f:
    #     SCENARIOS = json.load(f)["Ours"]
    run(SCENARIOS)



# import matplotlib.pyplot as plt
# import seaborn as sns
# import numpy as np
# import os

# # 确保保存路径存在
# if not os.path.exists("imgs"): os.makedirs("imgs")

# # --- 绘图参数设定 ---
# FIXED_GR_VMAX = 10
# FRAME_TICK_STEP = 500  # 多少帧显示一个刻度
# SAMPLE_STEP = 20       # 对应你 get_gr_evolution 里的步长

# for i in range(1):
#     num_exps = len(paths)
    
#     # 创建画布：增加宽度以容纳右侧 colorbar
#     fig, axes = plt.subplots(num_exps, 1, figsize=(15, 4 * num_exps), sharex=True)
#     if num_exps == 1: axes = [axes]

#     all_variances = {} 

#     for idx, (exp_name, fps) in enumerate(paths.items()):
#         df_exp = pd.read_csv(fps[i] + "/pos.csv")
#         all_variances[exp_name] = get_density_variance(df_exp)
#         frames, r_centers, gr_matrix = get_gr_evolution(df_exp)
        
#         ax = axes[idx]
        
#         # 绘制热力图 (cbar=False 关闭单个子图的 colorbar)
#         im = ax.imshow(gr_matrix, aspect='auto', origin='lower',
#                        extent=[frames[0], frames[-1], r_centers[0], r_centers[-1]],
#                        cmap='viridis', vmin=0, vmax=FIXED_GR_VMAX)
        
#         # --- 坐标轴刻度控制 ---
#         # X 轴：设置每 500 帧一个刻度
#         xticks = np.arange(frames[0], frames[-1], FRAME_TICK_STEP)
#         ax.set_xticks(xticks)
        
#         # Y 轴：设置距离 r 的刻度 (例如每隔 2 个单位显示一个)
#         ax.set_yticks(np.arange(0, r_centers[-1] + 1, 2))
        
#         # 样式美化
#         ax.set_title(f"g(r) Evolution: {exp_name}", fontsize=14, pad=10)
#         ax.set_ylabel("Distance r")
        
#         if idx == num_exps - 1:
#             ax.set_xlabel("Frame")

#     # --- 创建全局 Colorbar ---
#     # 调整布局，为右侧 Colorbar 腾出空间 (rect=[left, bottom, right, top])
#     fig.tight_layout(rect=[0, 0, 0.92, 1])
    
#     # 添加一个专门放置 colorbar 的 axes [x, y, width, height]
#     cbar_ax = fig.add_axes([0.94, 0.15, 0.02, 0.7]) 
#     cbar = fig.colorbar(im, cax=cbar_ax)
#     cbar.set_label('g(r) Value', fontsize=12)

#     # 保存并展示
#     save_path = f"imgs/gr_combined_matplotlib_{i}.png"
#     plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
#     print(f"Saved: {save_path}")
#     plt.show()

#     # 绘制 density variance 比较图
#     plot_density_comparison(all_variances, f"imgs/density_variance_comparison_{i}.png")



# import matplotlib.pyplot as plt
# import seaborn as sns
# import numpy as np

# # --- 手动设定 g(r) 的最大值，所有图都将使用这个值 ---
# # 根据你数据的实际范围调整，例如 5.0, 10.0, 15.0 等
# FIXED_GR_VMAX = 10
# # 如果 g(r) 的最小值你想固定，也可以设 vmin，通常 g(r) >= 0，所以 vmin=0 是合理的默认值

# for i in range(1):
#     num_exps = len(paths)
    
#     # 创建子图画布
#     fig, axes = plt.subplots(num_exps, 1, figsize=(14, 4 * num_exps), sharex=True)
#     if num_exps == 1: axes = [axes]

#     all_variances = {} # 用于存储 density variance 结果，如果你需要的话

#     for idx, (exp_name, fps) in enumerate(paths.items()):
#         # 读取数据
#         df_exp = pd.read_csv(fps[i] + "/pos.csv")
        
#         # 计算 Density Variance (保持原样，如果你需要这个指标)
#         all_variances[exp_name] = get_density_variance(df_exp)
        
#         # 计算 g(r)
#         frames, r_centers, gr_matrix = get_gr_evolution(df_exp)
        
#         # 在对应的子图上画热力图
#         ax = axes[idx]
#         sns.heatmap(gr_matrix, 
#                     xticklabels=frames[::5], 
#                     yticklabels=np.round(r_centers, 1), 
#                     ax=ax, 
#                     cmap='viridis', 
#                     vmin=0,           # 默认从 0 开始
#                     vmax=FIXED_GR_VMAX, # 使用手动设定的最大值
#                     cbar_kws={'label': 'g(r)'})
        
#         ax.set_title(f"g(r) Evolution: {exp_name} (Trial {i}) [Fixed Scale {FIXED_GR_VMAX}]", fontsize=14)
#         ax.set_ylabel("Distance r")
        
#         if idx == num_exps - 1:
#             ax.set_xlabel("Frame")
#         else:
#             ax.set_xlabel("") # 非最下面子图不显示 X 轴标签

#     plt.tight_layout()
#     plt.savefig(f"imgs/gr_combined_comparison_{i}.png")
#     plt.show() # 及时关闭画布

#     # 绘制 density variance 比较图 (如果你有的话)
#     plot_density_comparison(all_variances, f"imgs/density_variance_comparison_{i}.png")
