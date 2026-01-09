import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("\n1. 加载 Iris 数据集")
print("-" * 50)
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

df = pd.DataFrame(X, columns=feature_names)
df["target"] = y
df["class"] = df["target"].apply(lambda i: target_names[i])

print(df.head())

print("\n2. 简单可视化（二维散点）")
print("-" * 50)
plt.figure(figsize=(6, 4))
for cls in np.unique(y):
    plt.scatter(X[y == cls, 0], X[y == cls, 1], label=target_names[cls], s=30)
plt.xlabel(feature_names[0])
plt.ylabel(feature_names[1])
plt.title("Iris Scatter")
plt.legend()
plt.tight_layout()
plt.show()

print("\n3. 数据集划分")
print("-" * 50)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
print(f"训练集大小: {X_train.shape[0]} 样本")
print(f"测试集大小: {X_test.shape[0]} 样本")

print("\n4. 模型构建与训练")
print("-" * 50)
dt_model = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=3,
    random_state=42
)
dt_model.fit(X_train, y_train)
print("模型训练完成!")

print("\n5. 预测与评价")
print("-" * 50)
y_pred = dt_model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"准确率: {acc:.4f}")
print("\n分类报告:")
print(classification_report(y_test, y_pred, target_names=target_names))
print("混淆矩阵:")
print(cm)

print("\n6. 可视化（决策树 + 混淆矩阵）")
print("-" * 50)
plt.figure(figsize=(14, 6))
plot_tree(
    dt_model,
    feature_names=feature_names,
    class_names=target_names,
    filled=True,
    rounded=True
)
plt.title("Decision Tree (Iris)")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=target_names,
    yticklabels=target_names
)
plt.xlabel("预测标签")
plt.ylabel("真实标签")
plt.title("混淆矩阵")
plt.tight_layout()
plt.show()

print("\n7. 决策规则文本")
print("-" * 50)
print(export_text(dt_model, feature_names=feature_names))
