import tensorflow as tf
from tensorflow.keras import layers, initializers, Model
from tensorflow.keras.layers import Embedding, Input, TimeDistributed, Dense, Dot, Activation, Lambda, Add, Dropout
class S6(Model):
    def __init__(self, seq_len, d_model, state_size):
        super(S6, self).__init__()
        self.batchsize=8
        self.fc1 = TimeDistributed(Dense(d_model, kernel_initializer='glorot_uniform',trainable=True))
        self.fc2 =TimeDistributed(Dense(state_size, kernel_initializer='glorot_uniform',trainable=True))
        self.fc3 = TimeDistributed(Dense(state_size, kernel_initializer='glorot_uniform',trainable=True) )

        self.seq_len = seq_len
        self.d_model = d_model
        self.state_size = state_size
        self.B = self.add_weight(shape=(self.batchsize,self.seq_len, self.state_size),
                                 initializer='zeros',trainable=True)
        self.C = self.add_weight(shape=(self.batchsize,self.seq_len, self.state_size),
                                 initializer='zeros',  trainable=True)
        self.delta = self.add_weight(shape=(self.batchsize,self.seq_len, self.d_model),
                                 initializer='zeros',  trainable=True)
        self.dA = self.add_weight(shape=( self.batchsize,self.seq_len, self.d_model, self.state_size),
                                   initializer='zeros',  trainable=True)
        self.dB = self.add_weight(shape=( self.batchsize,self.seq_len,self. d_model,self. state_size),
                                  initializer='zeros',  trainable=True)
        self.h = self.add_weight(shape=( self.batchsize,self.seq_len, self.d_model, self.state_size),
                                     initializer='zeros',  trainable=True)
        self.y = self.add_weight(shape=( self.batchsize,self.seq_len,self. d_model),
                                    initializer='zeros',  trainable=True)

        # # A is a trainable parameter
        # initializer = tf.initializers.GlorotUniform()
        # self.A = tf.Variable(initializer(shape=(d_model, state_size)), trainable=True)
        # self.A= tf.Variable(tf.nn.l2_normalize(self.A, axis=-1), trainable=True)
        #
        # # Initializing tensors B, C, delta, dA, dB, h, and y
        # self.B = tf.Variable(tf.zeros( [seq_len, state_size]), trainable=True)
        # self.C = tf.Variable(tf.zeros([seq_len, state_size]), trainable=True)
        # self.delta = tf.Variable(tf.zeros([seq_len, d_model]), trainable=True)
        # self.dA = tf.Variable(tf.zeros([ seq_len, d_model, state_size]), trainable=True)
        # self.dB = tf.Variable(tf.zeros([seq_len, d_model, state_size]), trainable=True)
        # self.h = tf.Variable(tf.zeros([seq_len, d_model, state_size]), trainable=True)
        # self.y = tf.Variable(tf.zeros([seq_len, d_model]), trainable=True)

        # 使用 add_weight 初始化 A
        self.A = self.add_weight(shape=(d_model, state_size),
                                 initializer='glorot_uniform',
                                 trainable=True)
    def discretization(self):
        self.dB=tf.einsum("bld,bln->bldn", self.delta, self.B)
        self.dA=tf.exp(tf.einsum("bld,dn->bldn", self.delta, self.A))

    def call(self, x, training=True):

        # if not self.initialized:
        #     batch_size = tf.shape(x)[0]  # 动态获取批量大小
        #     # 使用 add_weight 初始化其他变量
        #     # self.B = self.add_weight(shape=(1,self.seq_len, self.state_size),
        #     #                          initializer='zeros',
        #     #                          trainable=True)
        #     # self.C = self.add_weight(shape=(1,self.seq_len, self.state_size),
        #     #                          initializer='zeros',
        #     #                          trainable=True)
        #     self.delta = self.add_weight(shape=(self.seq_len, self.d_model),
        #                                  initializer='zeros',
        #                                  trainable=True)
        #     self.dA = self.add_weight(shape=( self.seq_len, self.d_model, self.state_size),
        #                               initializer='zeros',
        #                               trainable=True)
        #     self.dB = self.add_weight(shape=( self.seq_len,self. d_model,self. state_size),
        #                               initializer='zeros',
        #                               trainable=True)
        #     self.h = self.add_weight(shape=( self.seq_len, self.d_model, self.state_size),
        #                              initializer='zeros',
        #                              trainable=True)
        #     self.y = self.add_weight(shape=( self.seq_len,self. d_model),
        #                              initializer='zeros',
        #                              trainable=True)
        #     # 标记为已初始化
        #     self.initialized = True
        #x=tf.expand_dims(x,axis=0)
        batch = tf.shape(x)[0]
        self.B=self.B[:batch]
        self.C=self.C[:batch]
        self.delta=self.delta[:batch]
        self.h=self.h[:batch]
        self.y=self.y[:batch] 
        self.A=tf.nn.l2_normalize(self.A, axis=-1)
        self.B=self.fc2(x)
        self.C=self.fc3(x)
        self.delta=tf.nn.softplus(self.fc1(x))
        self.discretization()
        self.h= tf.einsum('bldn,bldn->bldn', self.dA, self.h)
        self.h=self.h+tf.expand_dims(x, axis=-1) * self.dB
        self.y=tf.einsum('bln,bldn->bld', self.C, self.h)
        return self.y
class RMSNorm(layers.Layer):
    def __init__(self, d_model, epsilon=1e-8):
        super(RMSNorm, self).__init__()
        self.epsilon = epsilon
        self.scale = self.add_weight(name='scale',
                                     shape=(d_model,),
                                     initializer='ones',
                                     trainable=True)

    def call(self, x):
        rms = tf.math.rsqrt(tf.reduce_mean(tf.square(x), axis=-1, keepdims=True) + self.epsilon)
        output = x * rms*self.scale
        return output
class CustomDense(tf.keras.layers.Layer):
    def __init__(self, units, **kwargs):
        super(CustomDense, self).__init__(**kwargs)
        self.units = units
    def build(self, input_shape):
        self.w = self.add_weight(shape=(input_shape[-1], self.units),
                                 initializer='random_normal',
                                 trainable=True)
        self.b = self.add_weight(shape=(self.units,),
                                 initializer=tf.keras.initializers.Constant(1.0),  # 先用0初始化
                                 trainable=True)
    def call(self, inputs):
        return tf.matmul(inputs, self.w) + self.b

class MambaBlock(Model):
    def __init__(self, seq_len, d_model, state_size):
        super(MambaBlock, self).__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.state_size = state_size
        self.inp_proj = TimeDistributed(Dense(2*d_model,trainable=True))
        self.out_proj = TimeDistributed(Dense(d_model, use_bias=True,trainable=True))

        # For residual skip connection
        self.D = TimeDistributed(Dense(2*d_model,trainable=True))

        # # Set no weight decay for bias
        # self.out_proj.bias.set_weights_decay(False)
        #
        # # Initialize bias to a small constant value
        # self.out_proj.bias.assign(tf.constant(1.0, shape=(d_model,)))

        self.S6 = S6(seq_len, 2*d_model, state_size)

        # Add 1D convolution with kernel size 3
        self.conv = layers.Conv1D(filters=seq_len, kernel_size=3, padding='same')

        # Add linear layer for conv output
        self.conv_linear = TimeDistributed(Dense(2*d_model,trainable=True))

        # rmsnorm
        self.norm = RMSNorm(d_model)

    def call(self, x):
        x = self.norm(x)
        x_proj = self.inp_proj(x)
        # Transpose for convolution operation and then transpose back
        #x_conv = tf.transpose(self.conv(tf.transpose(x_proj, [0, 2, 1])), [0, 2, 1])
        x_conv = self.conv(x_proj)

        x_conv_act = tf.nn.silu(x_conv)

        x_conv_out = self.conv_linear(x_conv_act)

        x_ssm = self.S6(x_conv_out)

        x_act = tf.nn.silu(x_ssm)  # Swish activation

        x_residual = tf.nn.silu(self.D(x))

        x_combined = x_act * x_residual

        x_out = self.out_proj(x_combined)

        return x_out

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

class Mamba(Model):
    def __init__(self, seq_len, d_model, state_size,batch_size):
        super(Mamba, self).__init__()
        self.mamba_block1 = MambaBlock(seq_len, d_model, state_size,batch_size)
        self.mamba_block2 = MambaBlock(seq_len, d_model, state_size,batch_size)
        self.mamba_block3 = MambaBlock(seq_len, d_model, state_size,batch_size)

    def call(self, x):
        x = self.mamba_block1(x)
        x = self.mamba_block2(x)
        x = self.mamba_block3(x)
        return x

import tensorflow as tf
from tensorflow.keras import layers, Model
import numpy as np
def custom_gelu(x):
    c = tf.sqrt(2 / tf.constant(np.pi))
    return 0.5 * x * (1 + tf.tanh(c * (x + 0.044715 * tf.pow(x, 3))))

class FeedForward(Model):
    def __init__(self, d_model, inner_size, dropout=0.2):
        super().__init__()
        self.w_1 = layers.Dense(inner_size, activation='gelu')
        self.w_2 = layers.Dense(d_model)
        self.dropout = layers.Dropout(dropout,training=True)
        self.LayerNorm = layers.LayerNormalization(epsilon=1e-12)

    def call(self, input_tensor):
        hidden_states = self.w_1(input_tensor)
        #hidden_states = custom_gelu(hidden_states)
        hidden_states = self.dropout(hidden_states, training=True)
        hidden_states = self.w_2(hidden_states)
        hidden_states = self.dropout(hidden_states, training=True)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states

class MambaLayer(Model):
    def __init__(self,seq_len, d_model, d_state, dropout, num_layers):
        super().__init__()
        self.num_layers = num_layers
        self.seq_len = seq_len
        self.mamba = Mamba(seq_len=seq_len,d_model=d_model, state_size=d_state) # Adjust Mamba's arguments as per your TensorFlow implementation
        self.dropout = layers.Dropout(dropout, training=True)
        self.LayerNorm = layers.LayerNormalization(epsilon=1e-12)
        self.ffn = FeedForward(d_model=d_model, inner_size=d_model*4, dropout=dropout)
        self.norm = RMSNorm(d_model)

    def call(self, input_tensor):
        input_tensor=self.norm(input_tensor)
        hidden_states = self.mamba(input_tensor)
        if self.num_layers == 1:  # one Mamba layer without residual connection
            hidden_states = self.LayerNorm(self.dropout(hidden_states), training=True)
        else:  # stacked Mamba layers with residual connections
            hidden_states = self.LayerNorm(self.dropout(hidden_states, training=True) + input_tensor)
        hidden_states = self.ffn(hidden_states)
        return hidden_states


# x = torch.rand(batch_size, seq_len, d_model, device=device)
# # Create the Mamba model
# mamba = Mamba(seq_len, d_model, state_size, device)
#
# # rmsnorm
# norm = RMSNorm(d_model)
# x = norm(x)
#
# # Forward pass
# test_output = mamba(x)
# print(f"test_output.shape = {test_output.shape}")  # Should be [batch_size, seq_len, d_model]

