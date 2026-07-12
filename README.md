# NumPy Linear Regression

这是一个使用 NumPy 从零实现的一元线性回归项目。

项目没有使用 scikit-learn 中的现成线性回归模型，主要目的是理解：

- 线性回归模型
- 均方误差
- 梯度下降
- 训练集和测试集划分
- 模型评估
- 损失曲线

## 模型

线性回归模型：

\[
\hat{y} = wx + b
\]

损失函数使用均方误差：

\[
MSE = \frac{1}{n}\sum_{i=1}^{n}(\hat{y_i}-y_i)^2
\]

模型通过梯度下降更新权重和偏置。

## 项目结构

```text
numpy-linear-regression/
├── README.md
├── requirements.txt
├── outputs/
│   └── result.png
└── src/
    ├── linear_regression.py
    └── train.py