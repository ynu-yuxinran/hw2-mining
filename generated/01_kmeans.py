# -*- coding: utf-8 -*-
"""
HW2 第一步：KMeans 客户聚类模型
对应看板草图：图 1 —— KMeans 聚类散点图（客群画像）

流程：
    1. 读取 mall_customers_yuan.csv
    2. 选取 income（收入）与 balance（余额）两个特征
    3. StandardScaler 标准化（消除“万元”和“元”量级差异）
    4. KMeans 聚类（k=3, random_state=42, n_init=10）
    5. 打印每簇人数 / 平均收入 / 平均余额，并按象限起中文名
    6. 画散点图 + 质心，保存到 outputs/01_cluster.png

运行方式（在项目根目录执行）：
    python generated/01_kmeans.py
"""

import os

import matplotlib
matplotlib.use("Agg")  # 无界面后端，保证脚本直接跑也能出图

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==================== 0. 全局设置 ====================
# 防止图中中文显示为方块（Windows 系统自带 SimHei 黑体）
plt.rcParams['font.sans-serif'] = ['SimHei']
# 防止负号显示成方块
plt.rcParams['axes.unicode_minus'] = False

# 以脚本所在位置为基准定位项目根目录，避免“在别的目录运行就找不到文件”
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "mall_customers_yuan.csv")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
OUT_PNG = os.path.join(OUT_DIR, "01_cluster.png")

# ==================== 1. 读取数据 ====================
# utf-8-sig：兼容带 BOM 的 CSV（否则首列名会变成 \ufeffcustomer_id）
df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
print(f"数据读取成功：共 {len(df)} 条客户记录")

# ==================== 2. 选取特征 ====================
FEATURES = ["income", "balance"]
X = df[FEATURES].copy()

# ==================== 3. 标准化 ====================
# income 单位约为“万元”，balance 单位是“元”，直接聚类会被余额主导，
# 所以先用 StandardScaler 变成均值 0、标准差 1 的同一量级。
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==================== 4. KMeans 聚类 ====================
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(X_scaled)  # 每条客户记录所属的簇编号 0/1/2

# 把质心从“标准化空间”还原回“原始单位（万元/元）”，方便解释和画图
centers = scaler.inverse_transform(kmeans.cluster_centers_)

# ==================== 5. 统计每簇并起中文名 ====================
# 全体客户的收入均值、余额均值（画图时作为参考虚线）
income_mid = df["income"].mean()
balance_mid = df["balance"].mean()

# 统计表：人数、平均收入、平均余额
stats = df.groupby("cluster").agg(
    人数=("customer_id", "count"),
    平均收入=("income", "mean"),
    平均余额=("balance", "mean"),
).reset_index()

# 按“收入 + 余额”的综合高低把三个簇排成低、中、高三档，再起中文名。
# 做法：先把两列各自缩放到 0~1 再相加打分，分数越高客群越“重”。
score = (
    (stats["平均收入"] - stats["平均收入"].min())
    / (stats["平均收入"].max() - stats["平均收入"].min())

    + (stats["平均余额"] - stats["平均余额"].min())
    / (stats["平均余额"].max() - stats["平均余额"].min())
)

# 三档客群的中文名（k=3 时正好对应）
TIER_NAMES = ["普通大众客户", "中等消费客群", "高价值客户"]

cluster_names = {}
# 按分数从低到高排序，依次套用三档名字
ranked = stats.assign(分数=score).sort_values("分数")["cluster"].tolist()
for i, c in enumerate(ranked):
    name = TIER_NAMES[i] if i < len(TIER_NAMES) else f"客群{c}"
    cluster_names[int(c)] = name

stats["客群名称"] = stats["cluster"].map(cluster_names)
df["客群名称"] = df["cluster"].map(cluster_names)

# ---------- 终端打印统计结果 ----------
print("\n" + "=" * 66)
print("KMeans 聚类结果统计（k=3, random_state=42, n_init=10）")
print("=" * 66)
print(f"{'簇':<4}{'客群名称':<14}{'人数':>6}{'占比':>9}{'平均收入(万元)':>15}{'平均余额(元)':>16}")
print("-" * 66)
for _, row in stats.sort_values("cluster").iterrows():
    ratio = row["人数"] / len(df) * 100
    print(f"{int(row['cluster']):<5}{row['客群名称']:<14}"
          f"{int(row['人数']):>5}{ratio:>8.1f}%"
          f"{row['平均收入']:>14.2f}{row['平均余额']:>16,.0f}")
print("-" * 66)
print(f"全体客户平均收入：{income_mid:.2f} 万元；平均余额：{balance_mid:,.0f} 元")

# 各簇的结论一句话，方便后面写看板文案
print("\n【客群画像简述】")
for c in sorted(cluster_names):
    row = stats.loc[stats["cluster"] == c].iloc[0]
    print(f"  簇 {c} · {cluster_names[c]}：{int(row['人数'])} 人，"
          f"平均收入 {row['平均收入']:.2f} 万元，平均余额 {row['平均余额']:,.0f} 元")

# ==================== 6. 绘制散点图 ====================
# 颜色与草图中“蓝 / 紫 / 绿”的配色风格保持一致
COLORS = ["#4C9BE8", "#9B72CF", "#5DBB63"]

fig, ax = plt.subplots(figsize=(8, 6), dpi=150)

# 逐簇画散点，图例里直接显示客群名称
for c in sorted(cluster_names):
    part = df[df["cluster"] == c]
    ax.scatter(part["income"], part["balance"],
               s=45, alpha=0.75, color=COLORS[c % len(COLORS)],
               edgecolors="white", linewidths=0.6,
               label=f"{cluster_names[c]}（{len(part)}人）")

# 质心：用黑色大“×”标出，并标注客群名
ax.scatter(centers[:, 0], centers[:, 1],
           s=260, marker="X", color="#1a1a1a",
           edgecolors="yellow", linewidths=1.2, zorder=5, label="簇质心")

for c, (cx, cy) in enumerate(centers):
    ax.annotate(cluster_names[c], (cx, cy),
                textcoords="offset points", xytext=(0, 14),
                ha="center", fontsize=9, color="#1a1a1a",
                bbox=dict(boxstyle="round,pad=0.25", fc="white",
                          ec="#999999", alpha=0.85))

# 用虚线画出全体均值，辅助理解“高/低”的分界
ax.axvline(income_mid, color="gray", linestyle="--", linewidth=1, alpha=0.6)
ax.axhline(balance_mid, color="gray", linestyle="--", linewidth=1, alpha=0.6)

ax.set_title("图1：KMeans 聚类散点图（客群画像）", fontsize=14, pad=12)
ax.set_xlabel("收入 income（万元）", fontsize=11)
ax.set_ylabel("余额 balance（元）", fontsize=11)
ax.grid(True, linestyle=":", alpha=0.4)
ax.legend(loc="upper left", fontsize=9, framealpha=0.9)

fig.tight_layout()

# 保存图片（输出目录不存在时自动创建）
os.makedirs(OUT_DIR, exist_ok=True)
fig.savefig(OUT_PNG, bbox_inches="tight")
plt.close(fig)

print(f"\n散点图已保存：{OUT_PNG}")
