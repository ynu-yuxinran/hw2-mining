# -*- coding: utf-8 -*-
"""
HW2 第二步：随机森林分类模型（双模型中的“模型二”）
对应看板草图：图 2 —— 特征重要性柱状图（分类模型）

任务：
    1. 读取 mall_customers_yuan.csv
    2. 构造标签：balance > 平均余额 → 1（高价值客户），否则 0（普通客户）
    3. 特征 = age / income / product_count + gender / city（One-Hot 编码）
    4. 8:2 划分训练集与测试集（random_state=42）
    5. 训练 RandomForestClassifier（random_state=42），打印准确率与混淆矩阵
    6. 画特征重要性柱状图 → outputs/02_feature_importance.png

运行方式（在项目根目录执行）：
    python generated/02_classification.py
"""

import os

import matplotlib
matplotlib.use("Agg")  # 无界面后端，保证脚本直接跑也能出图

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ==================== 0. 全局设置 ====================
# 防止图中中文显示为方块（Windows 自带黑体 SimHei）
plt.rcParams['font.sans-serif'] = ['SimHei']
# 防止负号显示成方块
plt.rcParams['axes.unicode_minus'] = False

# 以脚本位置定位项目根目录，保证在任意目录下运行都能找到数据
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "mall_customers_yuan.csv")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
OUT_PNG = os.path.join(OUT_DIR, "02_feature_importance.png")

# ==================== 1. 读取数据 ====================
df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
print(f"数据读取成功：共 {len(df)} 条客户记录")

# ==================== 2. 构造标签 ====================
# 余额高于全表平均值的客户视为“高价值客户”(1)，否则为“普通客户”(0)
balance_mean = df["balance"].mean()
df["label"] = (df["balance"] > balance_mean).astype(int)

print(f"全表平均余额：{balance_mean:,.0f} 元")
print(f"标签分布：高价值客户 {int((df['label'] == 1).sum())} 人，"
      f"普通客户 {int((df['label'] == 0).sum())} 人")
print("注意：标签由 balance 构造，因此 balance 不能再作为特征，否则会造成标签泄露。")

# ==================== 3. 特征与预处理 ====================
NUM_FEATURES = ["age", "income", "product_count"]  # 数值特征
CAT_FEATURES = ["gender", "city"]                  # 文本特征
FEATURES = NUM_FEATURES + CAT_FEATURES

X = df[FEATURES]
y = df["label"]

# 数值特征原样保留，文本特征做独热编码（每个取值变成 0/1 的一列）
preprocess = ColumnTransformer(
    transformers=[
        ("num", "passthrough", NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ]
)

# ==================== 4. 划分训练集 / 测试集 ====================
# test_size=0.2 即 8:2；stratify=y 保证训练集和测试集里两类客户比例一致
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n训练集：{len(X_train)} 条；测试集：{len(X_test)} 条")

# ==================== 5. 训练随机森林 ====================
# 预处理 + 模型打包成 Pipeline，调用一次即可完成“编码 → 训练/预测”
model = Pipeline(steps=[
    ("preprocess", preprocess),
    ("rf", RandomForestClassifier(random_state=42)),
])
model.fit(X_train, y_train)

# 在测试集上预测并评估（这才是“真实”的准确率，不能用训练集自评）
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("\n" + "=" * 52)
print("随机森林分类模型评估结果")
print("=" * 52)
print(f"测试集准确率 Accuracy：{acc:.4f}（{acc * 100:.2f}%）")

# 混淆矩阵：行为真实类别，列为预测类别
cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(
    cm,
    index=["真实：普通客户", "真实：高价值客户"],
    columns=["预测：普通客户", "预测：高价值客户"],
)
print("\n混淆矩阵：")
print(cm_df.to_string())

# 顺手解释对角线含义，方便课堂讲
print(f"\n  - 普通客户判对：{cm[0, 0]} 人；误判为高价值：{cm[0, 1]} 人")
print(f"  - 高价值客户判对：{cm[1, 1]} 人；误判为普通：{cm[1, 0]} 人")

# ==================== 6. 特征重要性 ====================
# 取出 One-Hot 之后所有“编码列”的名字，与 importance 一一对应
encoded_names = model.named_steps["preprocess"].get_feature_names_out()
importances = model.named_steps["rf"].feature_importances_

# 把独热列合并回原始特征（例如 3 个城市列的重要度相加 = “城市”这个特征）
CN_NAMES = {
    "age": "年龄",
    "income": "收入",
    "product_count": "产品数量",
    "gender": "性别",
    "city": "城市",
}
grouped = {}
for name, imp in zip(encoded_names, importances):
    # 名字形如 "num__age" / "cat__city_昆明"，先去掉前缀 "num__" / "cat__"
    body = name.split("__", 1)[1]
    # 独热列名形如 "city_昆明"，需要还原到原始特征 city
    raw = body
    for f in CAT_FEATURES:
        if body.startswith(f + "_"):
            raw = f
            break
    grouped[CN_NAMES[raw]] = grouped.get(CN_NAMES[raw], 0.0) + imp

imp_series = pd.Series(grouped).sort_values(ascending=True)

print("\n特征重要性（One-Hot 各列已合并回原特征）：")
for name, imp in imp_series.sort_values(ascending=False).items():
    print(f"  {name:<6}{imp:.4f}")

# ---------- 画柱状图 ----------
fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
bars = ax.barh(imp_series.index, imp_series.values, color="#5DBB63", edgecolor="#2f7d36")
ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)

ax.set_title("图2：随机森林特征重要性（分类模型）", fontsize=14, pad=12)
ax.set_xlabel("重要性（importance）", fontsize=11)
ax.set_ylabel("特征", fontsize=11)
# 右侧留出一点空间，避免数值标签被裁掉
ax.set_xlim(0, imp_series.max() * 1.18)
ax.grid(axis="x", linestyle=":", alpha=0.4)
ax.set_axisbelow(True)

fig.tight_layout()
os.makedirs(OUT_DIR, exist_ok=True)
fig.savefig(OUT_PNG, bbox_inches="tight")
plt.close(fig)

print(f"\n特征重要性柱状图已保存：{OUT_PNG}")
