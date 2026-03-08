import numpy as np

def onehot(y):
    return np.identity(10)[y]

class C_cross_entropy:
    def forward(self, y_true, y_pred: np.ndarray):
        if len(y_true.shape) == 1:
            y_true = onehot(y_true)
        y_pred = y_pred - np.max(y_pred, axis=1, keepdims=True)
        exp_scores = np.exp(y_pred)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

        loss = -np.sum(y_true * np.log(probs + 1e-15)) / y_pred.shape[0]
        return loss, probs
    def __call__(self, y_true, y_pred):
        return self.forward(y_true, y_pred)
    def backward(self, y_true, y_pred: np.ndarray):
        # 计算梯度
        if len(y_true.shape) == 1:
            y_true = onehot(y_true)

        grad = (y_pred - y_true) / y_pred.shape[0]
        return grad

class SGD:
    def __init__(self, learning_rate=0.01, momentum=0.9, weight_decay=1e-4, epochs=10, num_batches=100, warmup_epochs=1):
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.weight_decay = weight_decay  # L2正则化系数
        self.initial_lr = learning_rate
        self.epochs = epochs
        self.num_batches = num_batches
        self.warmup_epochs = warmup_epochs
        self.current_epoch = 0
        self.current_batch = 0
        self.total_steps = epochs * num_batches
        self.warmup_steps = warmup_epochs * num_batches

        # 用于存储动量的缓存
        self.velocity = {}

    def step(self, layers):
        """
        更新所有层的参数，并计算当前学习率
        :param layers: 包含模型所有层的列表
        """
        # 计算当前全局步数
        global_step = self.current_epoch * self.num_batches + self.current_batch

        # 计算当前学习率（带warmup的余弦退火）
        if global_step < self.warmup_steps:
            # Warmup阶段：线性增加学习率，从一个小的初始值开始
            # 避免第0步时学习率为0的问题
            warmup_factor = float(global_step + 1) / float(self.warmup_steps)
            self.learning_rate = self.initial_lr * warmup_factor
        else:
            # 余弦退火阶段：余弦函数降低学习率
            progress = float(global_step - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps))
            self.learning_rate = self.initial_lr * 0.5 * (1.0 + np.cos(np.pi * progress))

        # 更新参数
        for i, layer in enumerate(layers):
            layer_id = id(layer)  # 使用层的唯一标识符作为键

            if hasattr(layer, 'weights') and hasattr(layer, 'grad_weights'):
                # 为该层的权重创建或获取速度缓存
                weight_key = f"{layer_id}_weights"
                if weight_key not in self.velocity:
                    self.velocity[weight_key] = np.zeros_like(layer.weights)

                # 应用L2正则化到梯度（权重衰减）
                if self.weight_decay > 0:
                    layer.grad_weights += self.weight_decay * layer.weights

                # 计算带momentum的速度更新
                self.velocity[weight_key] = self.momentum * self.velocity[weight_key] - self.learning_rate * layer.grad_weights
                layer.weights += self.velocity[weight_key]

                # 如果有偏置，也进行momentum更新（偏置通常不使用L2正则化）
                if hasattr(layer, 'biases') and hasattr(layer, 'grad_biases'):
                    bias_key = f"{layer_id}_biases"
                    if bias_key not in self.velocity:
                        self.velocity[bias_key] = np.zeros_like(layer.biases)

                    self.velocity[bias_key] = self.momentum * self.velocity[bias_key] - self.learning_rate * layer.grad_biases
                    layer.biases += self.velocity[bias_key]

            elif hasattr(layer, 'gamma') and hasattr(layer, 'dgamma'):
                # 对于BatchNorm层的gamma
                gamma_key = f"{layer_id}_gamma"
                if gamma_key not in self.velocity:
                    self.velocity[gamma_key] = np.zeros_like(layer.gamma)

                # BatchNorm的gamma通常也应用权重衰减，除非特殊指定
                if self.weight_decay > 0:
                    layer.dgamma += self.weight_decay * layer.gamma

                self.velocity[gamma_key] = self.momentum * self.velocity[gamma_key] - self.learning_rate * layer.dgamma
                layer.gamma += self.velocity[gamma_key]

                # 对于BatchNorm层的beta（通常不使用L2正则化）
                beta_key = f"{layer_id}_beta"
                if beta_key not in self.velocity:
                    self.velocity[beta_key] = np.zeros_like(layer.beta)

                self.velocity[beta_key] = self.momentum * self.velocity[beta_key] - self.learning_rate * layer.dbeta
                layer.beta += self.velocity[beta_key]

        # 更新批次计数
        self.current_batch += 1
        if self.current_batch >= self.num_batches:
            self.current_batch = 0
            self.current_epoch += 1

    def reset(self):
        """重置优化器状态"""
        self.current_epoch = 0
        self.current_batch = 0
        self.learning_rate = self.initial_lr
        self.velocity = {}  # 重置动量缓存