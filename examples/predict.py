# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pandas", "matplotlib", "numba", "scikit-learn", "seaborn"]
# ///
"""
预测示例 - 加载模型并评估
"""

import sys
sys.path.insert(0, '../src')

from predict import main

if __name__ == "__main__":
    main()
