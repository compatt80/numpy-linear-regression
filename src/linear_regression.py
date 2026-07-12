from __future__ import annotations

import numpy as np


class LinearRegressionGD:
    """使用梯度下降实现的一元线性回归模型。"""

    def __init__(
        self,
        learning_rate: float = 0.01,
        epochs: int = 1500,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate 必须大于 0。")

        if epochs <= 0:
            raise ValueError("epochs 必须大于 0。")

        self.learning_rate = learning_rate
        self.epochs = epochs

        self.weight: float | None = None
        self.bias: float | None = None
        self.loss_history: list[float] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        """使用训练数据学习 weight 和 bias。"""

        x = np.asarray(x, dtype=np.float64).reshape(-1)
        y = np.asarray(y, dtype=np.float64).reshape(-1)

        if len(x) != len(y):
            raise ValueError("x 和 y 的样本数量必须相同。")

        if len(x) == 0:
            raise ValueError("训练数据不能为空。")

        # 初始化模型参数
        self.weight = 0.0
        self.bias = 0.0
        self.loss_history = []

        sample_count = len(x)

        for epoch in range(self.epochs):
            # 1. 前向传播：计算预测值
            y_pred = self.weight * x + self.bias

            # 2. 计算预测误差
            error = y_pred - y

            # 3. 计算均方误差
            loss = float(np.mean(error**2))
            self.loss_history.append(loss)

            # 4. 计算损失函数对参数的梯度
            weight_gradient = float(
                (2.0 / sample_count) * np.sum(error * x)
            )

            bias_gradient = float(
                (2.0 / sample_count) * np.sum(error)
            )

            # 5. 使用梯度下降更新参数
            self.weight -= self.learning_rate * weight_gradient
            self.bias -= self.learning_rate * bias_gradient

            # 每隔一段时间打印训练情况
            if (epoch + 1) % 200 == 0 or epoch == 0:
                print(
                    f"Epoch {epoch + 1:4d}/{self.epochs}, "
                    f"Loss: {loss:.6f}, "
                    f"Weight: {self.weight:.4f}, "
                    f"Bias: {self.bias:.4f}"
                )

    def predict(self, x: np.ndarray) -> np.ndarray:
        """使用训练完成的模型进行预测。"""

        if self.weight is None or self.bias is None:
            raise RuntimeError("模型还没有训练，请先调用 fit()。")

        x = np.asarray(x, dtype=np.float64)

        return self.weight * x + self.bias