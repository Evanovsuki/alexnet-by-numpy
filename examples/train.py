# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pandas", "matplotlib", "numba", "scikit-learn", "seaborn"]
# ///
"""
训练示例 - 运行完整训练
"""

import sys
sys.path.insert(0, '../src')

from train import train_model

if __name__ == "__main__":
    train_model(
        epochs=30,
        batch_size=96,
        learning_rate=0.005,
        save_path='trained_model',
        warmup_epochs=3,
        momentum=0.9,
        weight_decay=1e-4
    )
