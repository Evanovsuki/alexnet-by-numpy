# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pandas", "matplotlib", "numba", "scikit-learn", "seaborn"]
# ///
"""
快速开始示例 - 训练一个简单的模型

这个脚本演示如何快速训练一个简化版 AlexNet 模型
"""

import sys
sys.path.insert(0, '../src')

from train import train_model

if __name__ == "__main__":
    # 快速测试：训练 3 个 epoch
    train_model(
        epochs=3,
        batch_size=64,
        learning_rate=0.001,
        save_path='quick_start_model',
        warmup_epochs=1,
        momentum=0.9,
        weight_decay=1e-4
    )
    print("快速测试完成！")
