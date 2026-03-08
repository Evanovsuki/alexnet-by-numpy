import numpy as np
import data

# 尝试导入numba
try:
    from numba import jit
    USE_NUMBA = True
    print("Numba已启用，将加速计算")
except ImportError:
    USE_NUMBA = False
    print("未安装Numba，将使用NumPy原生计算")
    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

# 优化MaxPooling2D函数
@jit(nopython=True, cache=True)
def maxpool_forward_numba(X, kernel_size, stride, padding, out_height, out_width, batch_size, channels):
    """
    使用Numba加速的MaxPooling前向传播
    """
    output = np.zeros((batch_size, out_height, out_width, channels))
    mask = np.zeros_like(X)

    for b in range(batch_size):
        for c in range(channels):
            for i in range(out_height):
                for j in range(out_width):
                    h_start = i * stride
                    h_end = h_start + kernel_size
                    w_start = j * stride
                    w_end = w_start + kernel_size

                    pool_region = X[b, h_start:h_end, w_start:w_end, c]
                    max_val = np.max(pool_region)
                    output[b, i, j, c] = max_val

                    # 找到最大值位置并标记
                    max_mask = (X[b, h_start:h_end, w_start:w_end, c] == max_val)
                    mask[b, h_start:h_end, w_start:w_end, c] = max_mask

    return output, mask

@jit(nopython=True, cache=True)
def maxpool_backward_numba(dout, mask, out_height, out_width, channels, batch_size, stride, kernel_size):
    """
    使用Numba加速的MaxPooling反向传播
    """
    dx = np.zeros_like(mask)

    for b in range(batch_size):
        for c in range(channels):
            for i in range(out_height):
                for j in range(out_width):
                    h_start = i * stride
                    h_end = h_start + kernel_size
                    w_start = j * stride
                    w_end = w_start + kernel_size

                    pool_mask = mask[b, h_start:h_end, w_start:w_end, c]
                    dx[b, h_start:h_end, w_start:w_end, c] += pool_mask * dout[b, i, j, c]

    return dx

class Linear():
    def __init__(self, in_dim, out_dim):
        self.in_dim = in_dim
        self.out_dim = out_dim
        # He初始化
        stddev = np.sqrt(2.0 / (in_dim + out_dim))
        self.weights = np.random.randn(in_dim, out_dim) * stddev
        self.biases = np.zeros((1, out_dim))

        # 记录梯度
        self.grad_weights = np.zeros_like(self.weights)
        self.grad_biases = np.zeros_like(self.biases)

        self.input_cache = None

    def forward(self, X):
        self.input_cache = X
        return np.dot(X, self.weights) + self.biases
    def __call__(self, X):
        return self.forward(X)

    def backward(self, output_grad):
        '''进行反向传播'''
        self.grad_weights = np.dot(self.input_cache.T, output_grad)
        self.grad_biases = np.sum(output_grad, axis=0, keepdims=True)
        return np.dot(output_grad, self.weights.T)

class ReLU():
    def __init__(self):
        self.input_cache = None

    def forward(self, X):
        self.input_cache = X
        return np.maximum(0, X)
    def __call__(self, X):
        return self.forward(X)

    def backward(self, output_grad):
        return output_grad * (self.input_cache > 0)

class Softmax():
    def __init__(self):
        self.input_cache = None

    def forward(self, X):
        self.input_cache = X
        # 为了数值稳定性，减去每行的最大值
        shifted_X = X - np.max(X, axis=1, keepdims=True)
        exp_X = np.exp(shifted_X)
        return exp_X / np.sum(exp_X, axis=1, keepdims=True)
    def __call__(self, X):
        return self.forward(X)

    def backward(self, output_grad):
        raise NotImplementedError("不使用softmax的反向传播")

# 优化im2col和col2im函数
@jit(nopython=True, cache=True)
def im2col_numba(x_padded, kernel_size, stride, out_height, out_width, batch_size, in_channels):
    """
    使用Numba加速的im2col函数
    """
    cols = np.zeros((batch_size * out_height * out_width,
                     in_channels * kernel_size * kernel_size))

    for i in range(kernel_size):
        for j in range(kernel_size):
            for b in range(batch_size):
                for oh in range(out_height):
                    for ow in range(out_width):
                        for c in range(in_channels):
                            x_row = b * out_height * out_width + oh * out_width + ow
                            x_col = i * kernel_size * in_channels + j * in_channels + c
                            cols[x_row, x_col] = x_padded[b,
                                                           i + oh * stride,
                                                           j + ow * stride,
                                                           c]

    return cols

@jit(nopython=True, cache=True)
def col2im_numba(cols, x_shape, kernel_size, stride, out_height, out_width, batch_size, in_channels):
    """
    使用Numba加速的col2im函数
    """
    dx_padded = np.zeros(x_shape)

    for i in range(kernel_size):
        for j in range(kernel_size):
            for b in range(batch_size):
                for oh in range(out_height):
                    for ow in range(out_width):
                        for c in range(in_channels):
                            x_row = b * out_height * out_width + oh * out_width + ow
                            x_col = i * kernel_size * in_channels + j * in_channels + c
                            dx_padded[b,
                                     i + oh * stride,
                                     j + ow * stride,
                                     c] += cols[x_row, x_col]

    return dx_padded

class Conv2D():
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        # He初始化
        fan_in = kernel_size * kernel_size * in_channels
        stddev = np.sqrt(2.0 / fan_in)
        self.weights = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * stddev
        self.bias = np.zeros((out_channels, 1, 1))

        # 记录梯度
        self.grad_weights = np.zeros_like(self.weights)
        self.grad_bias = np.zeros_like(self.bias)

        self.input_cache = None

    def forward(self, X):
        batch_size, in_height, in_width, in_channels = X.shape

        # 检查输入通道数是否匹配
        assert in_channels == self.in_channels, f"输入通道数({in_channels})与期望({self.in_channels})不符"

        # 计算输出尺寸
        out_height = (in_height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_width = (in_width + 2 * self.padding - self.kernel_size) // self.stride + 1

        # 添加填充
        if self.padding > 0:
            X_padded = np.pad(X, ((0, 0), (self.padding, self.padding),
                                 (self.padding, self.padding), (0, 0)), mode='constant')
        else:
            X_padded = X

        self.input_cache = X_padded  # 保存填充后的输入

        # 使用im2col方法优化卷积计算
        if USE_NUMBA:
            X_col = im2col_numba(X_padded, self.kernel_size, self.stride,
                                out_height, out_width, batch_size, in_channels)
        else:
            X_col = self._im2col(X_padded, out_height, out_width)

        W_col = self.weights.reshape(self.out_channels, -1)

        # 执行矩阵乘法
        output = np.dot(X_col, W_col.T) + self.bias.reshape(1, -1)
        output = output.reshape(batch_size, out_height, out_width, self.out_channels)

        return output

    def _im2col(self, x_padded, out_height, out_width):
        """
        将图像块转换为列向量，用于快速卷积计算
        """
        batch_size, in_height, in_width, in_channels = x_padded.shape
        kernel_size = self.kernel_size

        # 创建结果矩阵
        cols = np.zeros((batch_size * out_height * out_width,
                         in_channels * kernel_size * kernel_size))

        for i in range(kernel_size):
            for j in range(kernel_size):
                # 提取卷积窗口中的对应元素
                x_patch = x_padded[:,
                                  i:i + out_height * self.stride:self.stride,
                                  j:j + out_width * self.stride:self.stride,
                                  :]
                x_patch = x_patch.reshape(batch_size * out_height * out_width, in_channels)
                cols[:, i * kernel_size * in_channels + j * in_channels:
                         (i * kernel_size + j + 1) * in_channels] = x_patch

        return cols

    def __call__(self, X):
        return self.forward(X)

    def backward(self, dout):
        """
        Conv2D层的反向传播
        :param dout: 从后一层传来的梯度 (batch_size, out_height, out_width, out_channels)
        :return: 传给前一层的梯度 (batch_size, in_height, in_width, in_channels)
        """
        batch_size, out_h, out_w, out_c = dout.shape

        # 计算偏置梯度
        self.grad_bias = np.sum(dout, axis=(0, 1, 2)).reshape(-1, 1, 1)

        # 将dout重塑为2D矩阵
        dout_flat = dout.reshape(batch_size * out_h * out_w, out_c)

        # 获取输入的im2col形式
        X_padded = self.input_cache
        if USE_NUMBA:
            X_col = im2col_numba(X_padded, self.kernel_size, self.stride,
                                out_h, out_w, batch_size, self.in_channels)
        else:
            X_col = self._im2col(X_padded, out_h, out_w)

        # 计算权重梯度
        self.grad_weights = np.dot(dout_flat.T, X_col).reshape(
            self.out_channels, self.in_channels, self.kernel_size, self.kernel_size)

        # 计算输入梯度
        W_col = self.weights.reshape(self.out_channels, -1)

        # dx_col = dout_flat * W_col
        dx_col = np.dot(dout_flat, W_col)

        # 将dx_col转换回图像格式（col2im）
        if USE_NUMBA:
            dx_padded = col2im_numba(dx_col, X_padded.shape, self.kernel_size,
                                    self.stride, out_h, out_w, batch_size, self.in_channels)
        else:
            dx_padded = self._col2im(dx_col, X_padded.shape)

        # 如果有填充，需要移除填充得到最终梯度
        if self.padding > 0:
            dx = dx_padded[:, self.padding:-self.padding, self.padding:-self.padding, :]
        else:
            dx = dx_padded

        return dx

    def _col2im(self, cols, x_shape):
        """
        将列向量转换回图像格式
        """
        batch_size, in_height, in_width, in_channels = x_shape
        out_height = (in_height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_width = (in_width + 2 * self.padding - self.kernel_size) // self.stride + 1
        kernel_size = self.kernel_size

        dx_padded = np.zeros(x_shape)

        for i in range(kernel_size):
            for j in range(kernel_size):
                dx_patch = cols[:, i * kernel_size * in_channels + j * in_channels:
                                   (i * kernel_size + j + 1) * in_channels]
                dx_patch = dx_patch.reshape(batch_size, out_height, out_width, in_channels)

                # 更新对应位置
                dx_padded[:,
                         i:i + out_height * self.stride:self.stride,
                         j:j + out_width * self.stride:self.stride,
                         :] += dx_patch

        return dx_padded

class MaxPooling2D():
    def __init__(self, kernel_size, stride=1, padding=0):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, X):
        batch_size, height, width, channels = X.shape

        # 计算输出尺寸
        out_height = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1

        # 添加填充
        if self.padding > 0:
            X_padded = np.pad(X, ((0, 0), (self.padding, self.padding),
                                  (self.padding, self.padding), (0, 0)), mode='constant', constant_values=-np.inf)
        else:
            X_padded = X

        # 使用Numba优化的函数
        if USE_NUMBA:
            output, mask = maxpool_forward_numba(X_padded, self.kernel_size, self.stride, self.padding,
                                                out_height, out_width, batch_size, channels)
        else:
            # 初始化输出
            output = np.zeros((batch_size, out_height, out_width, channels))

            # 初始化最大值位置缓存
            mask = np.zeros_like(X_padded)

            # 对每个样本进行处理
            for b in range(batch_size):
                # 对每个通道进行池化
                for c in range(channels):
                    for i in range(out_height):
                        for j in range(out_width):
                            h_start = i * self.stride
                            h_end = h_start + self.kernel_size
                            w_start = j * self.stride
                            w_end = w_start + self.kernel_size

                            # 提取池化区域
                            pool_region = X_padded[b, h_start:h_end, w_start:w_end, c]

                            # 找到最大值
                            max_val = np.max(pool_region)
                            output[b, i, j, c] = max_val

                            # 标记最大值位置
                            max_mask = (X_padded[b, h_start:h_end, w_start:w_end, c] == max_val)
                            mask[b, h_start:h_end, w_start:w_end, c] = max_mask

        self.mask = mask  # 保存掩码用于反向传播
        return output

    def backward(self, dout):
        """
        MaxPooling2D层的反向传播
        :param dout: 从后一层传来的梯度 (batch_size, out_height, out_width, channels)
        :return: 传给前一层的梯度 (batch_size, in_height, in_width, in_channels)
        """
        batch_size, out_height, out_width, channels = dout.shape

        # 使用Numba优化的函数
        if USE_NUMBA:
            dx = maxpool_backward_numba(dout, self.mask, out_height, out_width, channels,
                                       batch_size, self.stride, self.kernel_size)
        else:
            # 初始化输入梯度
            dx = np.zeros_like(self.mask)

            # 根据最大值位置传递梯度
            for b in range(batch_size):
                for c in range(channels):
                    for i in range(out_height):
                        for j in range(out_width):
                            # 计算在原始输入中的区域
                            h_start = i * self.stride
                            h_end = h_start + self.kernel_size
                            w_start = j * self.stride
                            w_end = w_start + self.kernel_size

                            # 获取池化区域的掩码
                            pool_mask = self.mask[b, h_start:h_end, w_start:w_end, c]

                            # 将梯度分配到最大值位置
                            dx[b, h_start:h_end, w_start:w_end, c] += pool_mask * dout[b, i, j, c]

        # 如果有填充，需要移除填充得到最终梯度
        if self.padding > 0:
            dx = dx[:, self.padding:-self.padding, self.padding:-self.padding, :]

        return dx

    def __call__(self, X):
        return self.forward(X)

class BatchNormalization():
    def __init__(self, in_dim, momentum=0.9, epsilon=1e-5):
        self.in_dim = in_dim
        self.momentum = momentum
        self.epsilon = epsilon

        self.running_mean = np.zeros(in_dim)
        self.running_var = np.ones(in_dim)
        self.gamma = np.ones(in_dim)
        self.beta = np.zeros(in_dim)

        # 用于反向传播的缓存
        self.x_normalized = None
        self.batch_mean = None
        self.batch_var = None
        self.x_centered = None
        self.inv_std = None
        self.input_cache = None

    def forward(self, X, training=True):
        if training:
            # 根据输入维度计算均值和方差
            # 对于4维输入 (batch, height, width, channels)，我们需要对前三个维度求均值和方差
            if len(X.shape) == 4:  # 4D输入，如卷积层输出
                # 计算每个通道的均值和方差（在batch, height, width维度上）
                axis = (0, 1, 2)  # 对batch, height, width维度求均值
                mean = np.mean(X, axis=axis, keepdims=False)
                var = np.var(X, axis=axis, keepdims=False)

                # 标准化
                self.x_centered = X - mean
                self.batch_var = var
                self.batch_mean = mean
                self.inv_std = 1.0 / np.sqrt(var + self.epsilon)
                self.x_normalized = self.x_centered * self.inv_std

                # 更新运行统计量
                self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mean
                self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var
            else:  # 2D输入，如全连接层
                mean = np.mean(X, axis=0)
                var = np.var(X, axis=0)

                # 标准化
                self.x_centered = X - mean
                self.batch_var = var
                self.batch_mean = mean
                self.inv_std = 1.0 / np.sqrt(var + self.epsilon)
                self.x_normalized = self.x_centered * self.inv_std

                # 更新运行统计量
                self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mean
                self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var

            self.input_cache = X  # 保存输入以用于反向传播

            # 缩放和平移
            if len(X.shape) == 4:
                # 对于4D输入，gamma和beta需要扩展维度
                output = self.gamma * self.x_normalized + self.beta
            else:
                output = self.gamma * self.x_normalized + self.beta
        else:
            # 使用训练时累积的统计量
            if len(X.shape) == 4:
                # 对于4D输入，标准化
                x_norm = (X - self.running_mean) / np.sqrt(self.running_var + self.epsilon)
                output = self.gamma * x_norm + self.beta
            else:
                # 对于2D输入，标准化
                x_norm = (X - self.running_mean) / np.sqrt(self.running_var + self.epsilon)
                output = self.gamma * x_norm + self.beta

        return output
    def __call__(self, X, training=True):
        return self.forward(X, training)

    def backward(self, dout):
        """
        BatchNormalization层的反向传播
        :param dout: 从后一层传来的梯度
        :return: 传给前一层的梯度
        """
        # 根据输入维度处理反向传播
        if len(self.input_cache.shape) == 4:  # 4D输入
            # 计算关于gamma和beta的梯度
            # (batch, height, width, channels)
            self.dgamma = np.sum(dout * self.x_normalized, axis=(0, 1, 2))
            self.dbeta = np.sum(dout, axis=(0, 1, 2))

            # 计算关于标准化输出的梯度
            dx_norm = dout * self.gamma  # 广播到相同形状

            # 计算关于输入的梯度
            # 公式来自：https://kevinzakka.github.io/2016/09/14/batch_normalization/
            N = self.input_cache.shape[0] * self.input_cache.shape[1] * self.input_cache.shape[2]

            dx = (1.0 / N) * self.inv_std * (
                N * dx_norm
                - np.sum(dx_norm, axis=(0, 1, 2), keepdims=False)
                - self.x_normalized * np.sum(dx_norm * self.x_normalized, axis=(0, 1, 2), keepdims=False)
            )
        else:  # 2D输入
            N = dout.shape[0]

            # 计算关于gamma和beta的梯度
            self.dgamma = np.sum(dout * self.x_normalized, axis=0)
            self.dbeta = np.sum(dout, axis=0)

            # 计算关于标准化输出的梯度
            dx_norm = dout * self.gamma

            # 计算关于输入的梯度
            # 公式来自：https://kevinzakka.github.io/2016/09/14/batch_normalization/
            dx = (1.0 / N) * self.inv_std * (
                N * dx_norm
                - np.sum(dx_norm, axis=0)
                - self.x_normalized * np.sum(dx_norm * self.x_normalized, axis=0)
            )

        return dx

class Dropout():
    def __init__(self, rate):
        self.rate = rate
    def forward(self, X, training=True):
        if training:
            self.mask = (np.random.rand(*X.shape) > self.rate) / (1.0 - self.rate)
            return X * self.mask
        else:
            return X
    def __call__(self, X, training=True):
        return self.forward(X, training)
    def backward(self, grad_output):
        return grad_output * self.mask

class Flatten():
    def __init__(self, input_shape=None):
        self.input_shape = input_shape

    def forward(self, X):
        # 保存原始输入形状，用于反向传播
        self.input_shape = X.shape
        return X.reshape(X.shape[0], -1)

    def __call__(self, X):
        return self.forward(X)

    def backward(self, grad_output):
        # 使用保存的原始输入形状重塑梯度
        return grad_output.reshape(self.input_shape)
