import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import pdist, squareform
import os
import json
# --- 配置参数 ---
SOCIAL_THRESHOLD = 2  # 定义社交距离（米）
AREA_SIZE = (20, 20)    # 场景大小

def calculate_pure_spatial_metrics(csv_path, label):
    df = pd.read_csv(csv_path)
    frames = sorted(df['frame'].unique())
    sample_frames = frames[::20] # 每20帧采样一次
    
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

# --- 执行对比 ---
paths = {
	"Ours": ["/home/liuyibo/myrepo/unity/LAMB/ReplayLog/0119-1334"],
	# "w/o Decision Module": ["/home/liuyibo/myrepo/unity/LAMB/ReplayLog/0119-152320"],
	# "no grouping llm": "/home/liuyibo/myrepo/unity/LAMB/ReplayLog/0119-152323/pos.csv",
	# "w/o Dialog Module": ["/home/liuyibo/myrepo/unity/LAMB/ReplayLog/0119-152326"],
	# "w/o Cone Vision" : ["/home/liuyibo/myrepo/unity/LAMB/ReplayLog/0119-163802"],
	"Baseline": ["/home/liuyibo/myrepo/unity/LAMB/ReplayLog/0119-150055"]
}

# with open("expnames.json", "r") as f:
#     paths=json.load(f)

for i in range(1):
    summary_results = []
    plot_data = []

    for label, path in paths.items():
        if not os.path.exists(path[i]+"/pos.csv"): continue
        
        res = calculate_pure_spatial_metrics(path[i]+"/pos.csv", label)
        summary_results.append({
            "Method": res["Method"],
            "ANND (Lower=Better Grouping)": f"{res['Final ANND (m) ↓']:.2f}m",
            "Avg Social Neighbors": f"{res['Avg Neighbors ↑']:.2f}",
            "Spatial Variance (Peak)": f"{res['Max Variance ↑']:.3f}"
        })
        # print(summary_results[-1])
        for d in res["dist_list"]:
            plot_data.append({"Experiment": label, "Distance": d})

    print(pd.DataFrame(summary_results).to_string(index=False))

# # 绘制距离分布
# plt.figure(figsize=(10, 6))
# sns.violinplot(data=pd.DataFrame(plot_data), x="Experiment", y="Distance", inner="quartile")
# plt.axhline(y=SOCIAL_THRESHOLD, color='r', linestyle='--', label='Social Dist')
# plt.title("Emergent Social Structure: Inter-Agent Distance Distribution")
# plt.show()
# plt.savefig("imgs/annd_distance_distribution.png", dpi=300)


# #-----
# plt.figure(figsize=(12, 6), facecolor='white')

# # 绘制实心填充的核密度估计图
# for label in exp_files.keys():
#     subset = [d for d in plot_data if d['Experiment'] == label]
#     distances = [d['Distance'] for d in subset]
    
#     # fill=True 确保下面是实心的
#     sns.kdeplot(distances, label=label, fill=True, alpha=0.3, linewidth=2)


# # 2. 重点突出 0-2m 区域
# plt.axvline(x=SOCIAL_THRESHOLD, color='red', linestyle='--', linewidth=2, label='Social Threshold (2m)')
# # 添加一个半透明的阴影区，强调“社交核心区”
# plt.axvspan(0, SOCIAL_THRESHOLD, color='red', alpha=0.05)
# # plt.axvline(x=SOCIAL_THRESHOLD, color='red', linestyle='--', label='Social Threshold (2m)')
# plt.xlim(0, 5) # 聚焦于近距离观察聚集
# plt.xlabel("Inter-Agent Distance (m)")
# plt.ylabel("Density")
# plt.title("Spatial Density: Distribution of Agent Proximity", fontsize=14)
# plt.legend()

# plt.savefig("imgs/solid_distance_density.png", dpi=300, bbox_inches='tight')
# plt.show()



import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# 准备数据
df_plot = pd.DataFrame(plot_data)

plt.figure(figsize=(6, 4), facecolor='white')

# 1. 绘制光滑曲线 (KDE)
# fill=False: 不填充，仅保留线条
# common_norm=False: 每组独立归一化，解决远端数据稀释近端峰值的问题
sns.kdeplot(
    data=df_plot, 
    x="Distance", 
    hue="Experiment", 
    fill=False,       
    linewidth=2,      
    common_norm=False, 
    legend=True,
    # palette="muted"    # 柔和配色，适合多线叠加
)

# 在你的代码中加入这一行，标记出 Ours 的 ANND 数值
ours_annd = 1.78  # 填入你表格中的数值
plt.annotate(f'Ours ANND: {ours_annd}m', 
             xy=(ours_annd, 0.09), 
             xytext=(ours_annd-1.5, 0.105),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=5))

# 2. 关键：截断 X 轴，强制聚焦社交区域
# 建议设为 0-8m，这样 2m 的社交线就在左侧 1/4 处，非常符合审美
plt.xlim(0, 5) 

# 3. 社交阈值辅助线
plt.axvline(x=2.0, color='red', linestyle='--', linewidth=2, label='Social Threshold (2m)')
plt.axvspan(1, 3, color='red', alpha=0.05)

# 4. 样式细节
plt.xlabel("Inter-Agent Distance (m)", fontsize=12)
plt.ylabel("Density", fontsize=12)
# plt.title("Spatial Structure: Agent Proximity Distribution (Focus on 0-8m)", fontsize=14)

# 添加网格线方便对齐
plt.grid(axis='y', linestyle=':', alpha=0.5)
plt.legend(title="", loc='upper right')

# 保存
plt.savefig("imgs/smooth_line_distance_density_compare.png", dpi=300, bbox_inches='tight')
plt.show()
