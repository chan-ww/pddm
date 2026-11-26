import tensorflow as tf
from tensorflow.keras import layers, Model
import numpy as np

from dataclasses import dataclass
import math
from typing import Union
import tensorflow as tf
from tensorflow.keras.initializers import Constant
import tensorflow as tf

tf.compat.v1.experimental.output_all_intermediates(True)

#tf.config.run_functions_eagerly(True)
# 你的代码...

@dataclass
class ModelArgs:
    d_model: int
    n_layer: int
    vocab_size: int
    d_state: int = 20
    expand: int = 2
    dt_rank: Union[int, str] = 'auto'
    d_conv: int = 4
    pad_vocab_size_multiple: int = 8
    conv_bias: bool = True
    bias: bool = False

    def __post_init__(self):
        self.d_inner = int(self.expand * self.d_model)

        if self.dt_rank == 'auto':
            self.dt_rank = math.ceil(self.d_model / 16)

        if self.vocab_size % self.pad_vocab_size_multiple != 0:
            self.vocab_size += (self.pad_vocab_size_multiple
                                - self.vocab_size % self.pad_vocab_size_multiple)


# 使用ModelArgs创建参数实例
args = ModelArgs(
    d_model=400,
    n_layer=5,
    vocab_size=10000,
    d_state=20,
    expand=2,
    dt_rank='auto',
    d_conv=4,
    pad_vocab_size_multiple=8,
    conv_bias=True,
    bias=False
)


# 在TensorFlow模型中使用这些参数





class RMSNorm(layers.Layer):
    def __init__(self, d_model, epsilon=1e-5):
        super(RMSNorm, self).__init__()
        self.epsilon = epsilon
        self.scale = self.add_weight(name='scale',
                                     shape=(d_model,),
                                     initializer='ones',
                                     trainable=True)

    def call(self, x):
        rms = tf.sqrt(tf.reduce_mean(tf.square(x), axis=-1, keepdims=True) + self.epsilon)
        return x * self.scale / rms
class CustomLogInitializer(tf.keras.initializers.Initializer):
    def __init__(self, shape, dtype=tf.float32):
        self.shape = shape
        self.dtype = dtype

    def __call__(self, shape, dtype=None, **kwargs):
        A = tf.range(1, self.shape[1] + 1, dtype=self.dtype)
        A = tf.tile(A[None, :], [self.shape[0], 1])
        return tf.math.log(A)

class MambaBlock(tf.keras.layers.Layer):
    def __init__(self, args):
        super(MambaBlock, self).__init__()
        self.args = args

        self.in_proj = tf.keras.layers.Dense(args.d_inner * 2, use_bias=args.bias)

        self.conv1d = tf.keras.layers.Conv1D(
            filters=args.d_inner,
            kernel_size=args.d_conv,
            groups=1,
            padding='same',  # 注意这里的padding方式可能需要根据实际情况调整
            use_bias=args.conv_bias
        )
        self.norm = RMSNorm(args.d_model)
        self.x_proj = tf.keras.layers.Dense(args.dt_rank + args.d_state * 2, use_bias=False)
        self.dt_proj = tf.keras.layers.Dense(args.d_inner, use_bias=True)

        A = tf.tile(tf.range(1, args.d_state + 1)[None, :], [args.d_inner, 1])
        self.A_log = self.add_weight(shape=(args.d_inner, args.d_state),
                                     initializer=CustomLogInitializer((args.d_inner, args.d_state)),
                                     trainable=True)
        self.D = self.add_weight(shape=(args.d_inner,), initializer='ones', trainable=True)
        self.out_proj = tf.keras.layers.Dense(args.d_model, use_bias=args.bias)

    def call(self, x):
        x.set_shape([None, 50, 400])
        x = self.norm(x)
        l = tf.shape(x)[1]
        x_and_res = self.in_proj(x)
        x, res = tf.split(x_and_res, 2, axis=-1)

        x = tf.transpose(x, perm=[0, 2, 1])
        x = self.conv1d(x)
        x = x[:, :, :l]
        x = tf.transpose(x, perm=[0, 2, 1])

        x = tf.nn.silu(x)

        y = self.ssm(x)

        y *= tf.nn.silu(res)

        output = self.out_proj(y)

        return output

    def ssm(self, x):
        d_in, n = self.A_log.shape

        A = -tf.exp(tf.cast(self.A_log, tf.float32))
        D = tf.cast(self.D, tf.float32)

        x_dbl = self.x_proj(x)

        delta, B, C = tf.split(x_dbl, [self.args.dt_rank, n, n], axis=-1)
        delta = tf.nn.softplus(self.dt_proj(delta))

        y = self.selective_scan(x, delta, A, B, C, D)

        return y

    #@tf.function
    def selective_scan(self, u, delta, A, B, C, D):
        b = tf.shape(u)[0]
        l = tf.shape(u)[1]
        d_in = tf.shape(u)[2]
        n = tf.shape(A)[1]

        deltaA = tf.exp(tf.einsum('bld, dn -> bldn', delta, A))
        deltaB_u = tf.einsum('bld, bln, bld -> bldn', delta, B, u)

        #ys = []
        ys = tf.TensorArray(dtype=tf.float32, size=l)
        x = tf.zeros((b, d_in, n), dtype=deltaA.dtype)
        for i in range(l):
            x = deltaA[:, i] * x + deltaB_u[:, i]
            y = tf.einsum('bdn, bn -> bd', x, C[:, i, :])
            #ys.append(y)
            ys = ys.write(i, y)
        #y = tf.stack(ys, axis=1)
        y = ys.stack()  # 现在 y 是在同一图上下文中构建的张量
        y = tf.transpose(y, perm=[1, 0, 2])
        uD = u * D
        y =y+ uD

        return y





#
# class MambaBlock(Model):
#     def __init__(self, d_model, d_ssm_hidden, d_ssm_kernel, n_heads, diagonal_attention=False):
#         super().__init__()
#         # 输入的线性变换
#         self.Wx = layers.Dense(d_model * 2, use_bias=False)
#         # TensorFlow中SiLU激活函数
#         self.silu = tf.nn.silu
#         # 一维卷积
#         self.conv1d = layers.Conv1D(d_model * 2, kernel_size=d_ssm_kernel-1,
#                                     padding='same')  # padding计算方式的小差别
#         # 状态空间模型, 需要你自己定义StructuredSSM的TensorFlow版本
#         self.ssm = SSM(d_model * 2, d_ssm_hidden, n_heads,l_max=1, diagonal_attention=diagonal_attention)
#         # 输出的线性变换
#         self.Wy = layers.Dense(d_model, use_bias=False)
#
#     def call(self, x, attn_mask=None, padding_mask=None):
#         # 输入的线性变换
#         batchsize, seq_len, dim = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2]
#         print(dim)
#         print(batchsize)
#         print(seq_len)
#         print("////////**********")
#         x = tf.reshape(x, [batchsize, seq_len, dim])
#
#
#         x_ = self.Wx(x)
#         x_, z = tf.split(x_, 2, axis=-1)
#         # 一维卷积和SiLU激活
#         # channels=tf.shape(x_)[2]
#         # x_ = tf.transpose(x_, [0, 2, 1])  # 调整维度顺序
#         # x_ = tf.reshape(x_, [-1, tf.shape(x_)[1], channels])
#         # x_ = self.silu(self.conv1d(x_))
#         x_ = self.silu(self.conv1d(tf.transpose(x_, [0, 2, 1])))
#         x_ = tf.transpose(x_, [0, 2, 1])
#         # 状态空间模型的计算
#         y = self.ssm(x_, padding_mask)  # 假设你的StructuredSSM已经适配了TensorFlow
#         # 残差连接和输出变换
#         y = self.silu(y * z)
#         return self.Wy(y)
#

class PositionWiseFeedForward(Model):
    def __init__(self, d_model, hidden, drop_prob=0.1):
        super().__init__()
        self.linear1 = layers.Dense(hidden)
        self.linear2 = layers.Dense(d_model)
        self.relu = layers.ReLU()
        self.dropout = layers.Dropout(rate=drop_prob)

    def call(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.dropout(x, training=True)
        x = self.linear2(x)
        return x



class Mamba(Model):
    def __init__(self, d_model, d_pffn_hidden, dropout):
        super().__init__()
        # Mamba块
        self.mamba_block = MambaBlock(args)
        # 逐位置前馈网络，需要根据PositionwiseFeedForward的TensorFlow版本来调整
        self.pffn = PositionWiseFeedForward(d_model, d_pffn_hidden, dropout)
        self.dropout = layers.Dropout(dropout)
        self.layer_norm = layers.LayerNormalization(epsilon=1e-6)

    def call(self, x, attn_mask=None, padding_mask=None):
        # batchsize, seq_len, dim = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2]
        # x = tf.reshape(x, [batchsize, seq_len, dim])
        # Mamba块的计算
        x = self.mamba_block(x)
        # 残差连接和层归一化
        x = self.dropout(x, training=True)
        x = self.layer_norm(x + self.pffn(x))
        return x

class FeedForward(Model):
    def __init__(self, d_model, inner_size, dropout=0.2):
        super().__init__()
        self.w_1 = layers.Dense(inner_size, activation='gelu')
        self.w_2 = layers.Dense(d_model)
        self.dropout = layers.Dropout(dropout)
        self.LayerNorm = layers.LayerNormalization(epsilon=1e-12)

    def call(self, input_tensor):
        hidden_states = self.w_1(input_tensor)
        #hidden_states = custom_gelu(hidden_states)
        hidden_states = self.dropout(hidden_states, training=True)
        hidden_states = self.w_2(hidden_states)
        hidden_states = self.dropout(hidden_states, training=True)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states
def custom_gelu(x):
    c = tf.sqrt(2 / tf.constant(np.pi))
    return 0.5 * x * (1 + tf.tanh(c * (x + 0.044715 * tf.pow(x, 3))))
class MambaLayer(Model):
    def __init__(self, d_model, dropout, num_layers):
        super().__init__()
        self.num_layers = num_layers
        self.mamba = Mamba(d_model=d_model,d_pffn_hidden=64,dropout=dropout) # Adjust Mamba's arguments as per your TensorFlow implementation
        self.dropout = layers.Dropout(dropout)
        self.LayerNorm = layers.LayerNormalization(epsilon=1e-12)
        self.ffn = FeedForward(d_model=d_model, inner_size=d_model*4, dropout=dropout)

    def call(self, input_tensor):
        input_tensor.set_shape([None, 50, 400])
        hidden_states = self.mamba(input_tensor)
        if self.num_layers == 1:  # one Mamba layer without residual connection
            hidden_states = self.LayerNorm(self.dropout(hidden_states), training=True)
        else:  # stacked Mamba layers with residual connections
            hidden_states = self.LayerNorm(self.dropout(hidden_states, training=True) + input_tensor)
        hidden_states = self.ffn(hidden_states)
        return hidden_states

