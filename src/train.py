from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from linear_regression import LinearRegressionGD


def generate_data(
    sample_count: int = 200,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """生成带有随机噪声的一元线性数据。"""

    rng = np.random.default_rng(random_seed)

    # 生成 -5 到 5 之间的输入数据
    x = rng.uniform(-5.0, 5.0, size=sample_count)

    # 添加随机噪声，让数据更接近真实情况
    noise = rng.normal(
        loc=0.0,
        scale=2.0,
        size=sample_count,
    )

    # 数据真实关系：y = 3.5x + 2 + noise
    y = 3.5 * x + 2.0 + noise

    return x, y


def train_test_split(
    x: np.ndarray,
    y: np.ndarray,
    test_ratio: float = 0.2,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """手动把数据划分为训练集和测试集。"""

    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio 必须在 0 和 1 之间。")

    rng = np.random.default_rng(random_seed)

    indices = rng.permutation(len(x))

    test_count = int(len(x) * test_ratio)

    test_indices = indices[:test_count]
    train_indices = indices[test_count:]

    x_train = x[train_indices]
    y_train = y[train_indices]

    x_test = x[test_indices]
    y_test = y[test_indices]

    return x_train, x_test, y_train, y_test


def mean_squared_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """计算均方误差。"""

    return float(np.mean((y_true - y_pred) ** 2))


def r2_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """计算决定系数 R²。"""

    residual_sum = np.sum((y_true - y_pred) ** 2)
    total_sum = np.sum((y_true - np.mean(y_true)) ** 2)

    if total_sum == 0:
        raise ValueError("真实标签没有变化，无法计算 R²。")

    return float(1.0 - residual_sum / total_sum)


def save_result_figure(
    model: LinearRegressionGD,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> None:
    """保存回归结果和损失曲线。"""

    output_directory = Path("outputs")
    output_directory.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(12, 5),
    )

    # 左图：数据点与拟合直线
    axes[0].scatter(
        x_train,
        y_train,
        alpha=0.6,
        label="Train data",
    )

    axes[0].scatter(
        x_test,
        y_test,
        alpha=0.8,
        marker="x",
        label="Test data",
    )

    line_x = np.linspace(
        min(np.min(x_train), np.min(x_test)),
        max(np.max(x_train), np.max(x_test)),
        200,
    )

    line_y = model.predict(line_x)

    axes[0].plot(
        line_x,
        line_y,
        label="Fitted line",
    )

    axes[0].set_title("Linear Regression Result")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].legend()
    axes[0].grid(True)

    # 右图：训练损失曲线
    axes[1].plot(model.loss_history)
    axes[1].set_title("Training Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean Squared Error")
    axes[1].grid(True)

    figure.tight_layout()

    output_path = output_directory / "result.png"
    figure.savefig(output_path, dpi=150)

    plt.show()
    plt.close(figure)

    print(f"\n图像已保存到：{output_path}")


def main() -> None:
    # 1. 生成数据
    x, y = generate_data(
        sample_count=200,
        random_seed=42,
    )

    # 2. 划分训练集和测试集
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_ratio=0.2,
        random_seed=42,
    )

    print(f"训练集样本数量：{len(x_train)}")
    print(f"测试集样本数量：{len(x_test)}")
    print()

    # 3. 创建模型
    model = LinearRegressionGD(
        learning_rate=0.01,
        epochs=1500,
    )

    # 4. 训练模型
    model.fit(x_train, y_train)

    # 5. 在测试集上进行预测
    y_test_pred = model.predict(x_test)

    # 6. 计算测试集指标
    test_mse = mean_squared_error(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)

    print("\n训练完成")
    print("-" * 40)
    print(f"学习得到的 weight：{model.weight:.4f}")
    print(f"学习得到的 bias：  {model.bias:.4f}")
    print(f"真实 weight：       3.5000")
    print(f"真实 bias：         2.0000")
    print(f"测试集 MSE：        {test_mse:.4f}")
    print(f"测试集 R²：         {test_r2:.4f}")

    # 7. 保存结果图
    save_result_figure(
        model,
        x_train,
        y_train,
        x_test,
        y_test,
    )


if __name__ == "__main__":
    main()