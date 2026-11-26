#!/usr/bin/env python
# _*_ coding:utf-8 _*_
import pickle
from functools import partial

import math
import random
import json
import numpy as np
# import keras.layers
from AttentionModel import *
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import optimizers
import tensorflow_ranking as tfr
from tensorflow.keras.layers import Embedding, Input, TimeDistributed, Dense, Dot, Activation, Lambda, Add, Dropout
from tensorflow.keras import optimizers
from tensorflow.keras.layers import Input, Embedding, Dense, Concatenate, Flatten, Softmax
from tensorflow.keras import Model
from tensorflow.keras.losses import KLDivergence, CategoricalCrossentropy
from tensorflow.keras.layers import Softmax

from tensorflow.keras.layers import Layer
def BPR_LOSS(y_true, y_pred):
    x = tf.where(tf.equal(y_true, 1), y_pred, y_pred)
    x1, x2 = tf.split(x, 2, 1)
    bpr_loss = -K.mean(tf.math.log(tf.sigmoid(tf.subtract(x1, x2))))
    return bpr_loss




def ELU_activation(score):
    x1 = keras.layers.Lambda(lambda x: tf.math.exp(x))(score)
    x2 = keras.layers.Lambda(lambda x: x + 1)(score)
    return tf.where(score <= 0, x1, x2)


def get_embedding_encoder(config, entity_embedding_layer):
    LengthTable = {'title': config['title_length'],
                   'entity': config['max_entity_num']}
    input_length = 0
    PositionTable = {}
    for v in config['attrs']:
        PositionTable[v] = (input_length, input_length + LengthTable[v])
        input_length += LengthTable[v]
    print(PositionTable)
    news_input = Input((input_length,), dtype='int32')
    entity_input = keras.layers.Lambda(lambda x: x[:, PositionTable['entity'][0]:PositionTable['entity'][1]])(
        news_input)
    entity_emb = entity_embedding_layer(entity_input)
    model = Model(news_input, entity_emb)
    return model

def get_news_encoder_co1(config,word_num, word_embedding_matrix, entity_embedding_layer, llmmatrix,seed):
    llm_embedding = Embedding(llmmatrix.shape[0], llmmatrix.shape[1],
                              weights=[llmmatrix], trainable=True)
    LengthTable = {'title': config['title_length'],
                   'entity': config['max_entity_num']}
    input_length = 0
    PositionTable = {}
    for v in config['attrs']:
        PositionTable[v] = (input_length, input_length + LengthTable[v])
        input_length += LengthTable[v]
    word_embedding_layer = Embedding(word_num + 1, word_embedding_matrix.shape[1], weights=[word_embedding_matrix],
                                     trainable=True)
    news_input1 = Input((input_length+1,), dtype='float32')
    news_input,llm_input=news_input1[..., :input_length], news_input1[..., input_length:]

    title_input = keras.layers.Lambda(lambda x: x[:, PositionTable['title'][0]:PositionTable['title'][1]])(news_input)
    entity_input = keras.layers.Lambda(lambda x: x[:, PositionTable['entity'][0]:PositionTable['entity'][1]])(news_input)

    title_emb = word_embedding_layer(title_input)
    # title_emb = Dropout(0.2)(title_emb) (batch_size, config['title_length'], 300)

    entity_emb = entity_embedding_layer(entity_input)
    # entity_emb = Dropout(0.2)(entity_emb) #(batch_size, config['max_entity_num'], 100)

    title_co_emb = Self_Attention(20, 20)([title_emb, entity_emb, entity_emb])#(batch_size, config['title_length'], 400)
    entity_co_emb = Self_Attention(20, 20)([entity_emb, title_emb, title_emb])#(batch_size, config['max_entity_num'], 400)

    title_vecs = Self_Attention(20, 20)([title_emb, title_emb, title_emb])#(batch_size, config['title_length'], 400)
    title_vector = keras.layers.Add()([title_vecs, title_co_emb])#(batch_size, config['title_length'], 400)

    title_vector = Dropout(0.2)(title_vector)
    title_vec = AttLayer(400, seed)(title_vector)#(batch_size, 400)

    entity_vecs = Self_Attention(20, 20)([entity_emb, entity_emb, entity_emb])#(batch_size, config['max_entity_num'], 400)
    entity_vector = keras.layers.Add()([entity_vecs, entity_co_emb])#(batch_size, config['max_entity_num'], 400)

    entity_vector = Dropout(0.2)(entity_vector)
    entity_vec = AttLayer(400, seed)(entity_vector)#(batch_size, 400)

    feature = [title_vec, entity_vec]
    news_vec = keras.layers.Lambda(lambda x: tf.stack(x, axis=1))(feature)#(batch_size, 2, 400)
    news_vec = Dropout(0.2)(news_vec)
    news_vecs = AttLayer(400, seed)(news_vec)  # (batch_size, 400)
    news_vecs3 = AttLayer(400, seed)(news_vec)#(batch_size, 400)


    news_vecs = tf.expand_dims(news_vecs3,axis=1)
    news_vecs=TimeDistributed(Dense(400, activation='tanh'))(news_vecs)
    newsllm=llm_embedding(llm_input)
    newsllm= TimeDistributed(Dense(768, activation='tanh'))(newsllm)
    #
    #
    llm_co_emb = Self_Attention(20, 20)([newsllm, news_vecs, news_vecs])#1 400
    news_co_emb = Self_Attention(20, 20)([news_vecs, newsllm, newsllm])#1 400
    llm_vecs = Self_Attention(20, 20)([newsllm, newsllm, newsllm])#1 400
    llm_vector = keras.layers.Add()([llm_vecs, llm_co_emb])
    llm_vector = Dropout(0.2)(llm_vector)
    llm_vec = AttLayer(400, seed)(llm_vector)#400


    newsllm_vecs = Self_Attention(20, 20)([news_vecs, news_vecs, news_vecs])#1 400
    newsllm_vector = keras.layers.Add()([newsllm_vecs, news_co_emb])#1 400
    newsllm_vector = Dropout(0.2)(newsllm_vector)
    newsllm_vec = AttLayer(400, seed)(newsllm_vector)#400

    news_vecs = tf.squeeze(news_vecs,axis=1)
    feature1 = [news_vecs, llm_vec]
    news_vec1 = keras.layers.Lambda(lambda x: tf.stack(x, axis=1))(feature1)
    news_vec1 = Dropout(0.2)(news_vec1)#2 400
    news_vecs1 = AttLayer(400, seed)(news_vec1)#400
    news_vecs = keras.layers.Add()([news_vecs, news_vecs1])

    model = Model(news_input1,news_vecs)
    return model


def build_model(model_dim, num_heads):
    input_q = Input(shape=(None, model_dim))
    input_k = Input(shape=(None, model_dim))
    input_v = Input(shape=(None, model_dim))
    # MultiHeadAttention Layer
    output = MultiHeadAttention(num_heads=num_heads, key_dim=model_dim)(query=input_q, key=input_k,
                                                                                  value=input_v)

    return Model(inputs=[input_q, input_k, input_v], outputs=output)
def get_popularity_encoder(config, seed, t):
    LengthTable = {'title': config['title_length'],
                   'entity': config['max_entity_num']}
    input_length = 0
    PositionTable = {}
    for v in config['attrs']:
        PositionTable[v] = (input_length, input_length + LengthTable[v])
        input_length += LengthTable[v]

    entity_popularity_embedding_layer = Embedding(200, 200, trainable=True)
    time_embedding_layer = Embedding(505, 100, trainable=True)

    all_input = Input((input_length + 1,), dtype='float32')
    news_input = keras.layers.Lambda(lambda x: x[:, :input_length])(all_input)
    news_time_input = keras.layers.Lambda(lambda x: x[:, input_length:input_length + 1])(all_input)

    title_input = keras.layers.Lambda(lambda x: x[:, PositionTable['title'][0]:PositionTable['title'][1]])(news_input)
    entity_input = keras.layers.Lambda(lambda x: x[:, PositionTable['entity'][0]:PositionTable['entity'][1]])(
        news_input)

    title_emb = entity_popularity_embedding_layer(title_input)
    title_emb = Dropout(0.2)(title_emb)

    entity_emb = entity_popularity_embedding_layer(entity_input)
    entity_emb = Dropout(0.2)(entity_emb)

    title_co_emb = Self_Attention(400, 1)([title_emb, entity_emb, entity_emb])
    entity_co_emb = Self_Attention(400, 1)([entity_emb, title_emb, title_emb])

    title_vecs = Self_Attention(400, 1)([title_emb, title_emb, title_emb])
    title_vector = keras.layers.Add()([title_vecs, title_co_emb])

    title_vector = Dropout(0.2)(title_vector)
    title_vec = AttLayer(400, seed)(title_vector)

    entity_vecs = Self_Attention(400, 1)([entity_emb, entity_emb, entity_emb])
    entity_vector = keras.layers.Add()([entity_vecs, entity_co_emb])

    entity_vector = Dropout(0.2)(entity_vector)
    entity_vec = AttLayer(400, seed)(entity_vector)

    feature = [title_vec, entity_vec]
    news_vec = keras.layers.Lambda(lambda x: tf.stack(x, axis=1))(feature)
    news_vec = Dropout(0.2)(news_vec)
    news_vecs = AttLayer(400, seed)(news_vec)

    vec1 = Dense(256, activation='tanh')(news_vecs)
    vec1 = Dense(256)(vec1)
    vec1 = Dense(128, )(vec1)
    popularity_score = Dense(1, activation='sigmoid')(vec1)
    time_emb = time_embedding_layer(news_time_input)
    vec2 = Dense(64, activation='tanh')(time_emb)
    vec2 = Dense(64)(vec2)
    popularity_recency_score = Dense(1, activation='sigmoid')(vec2)
    popularity_recency_score = tf.keras.layers.Reshape((1,))(popularity_recency_score)

    popularity_fusion_score = keras.layers.Lambda(lambda x: x[0] * ((1/x[1])**t))([popularity_score, popularity_recency_score])

    model = Model(all_input, popularity_fusion_score)
    return model


def popularity_fusion(config):
    LengthTable = {'title': config['title_length'],
                   'entity': config['max_entity_num']}
    input_length = 0
    PositionTable = {}
    for v in config['attrs']:
        PositionTable[v] = (input_length, input_length + LengthTable[v])
        input_length += LengthTable[v]
    print(PositionTable)
    news_input_1 = Input((input_length,), dtype='int32')
    news_input_2 = Input((1,), dtype='int32')
    popularity_vec = keras.layers.Concatenate(axis=-1)([news_input_1, news_input_2])
    model = Model([news_input_1, news_input_2], popularity_vec)
    return model


def infoNCE_loss(user_vec, user_vec1, temperature=0.1):
    # 计算相似度矩阵
    similarity_matrix = tf.matmul(user_vec, user_vec1, transpose_b=True) / temperature

    # 生成标签，假设每个样本的对应正样本是其自身在user_vec1中的对应项
    batch_size = tf.shape(user_vec)[0]
    labels = tf.range(batch_size)

    # 将标签转换为one-hot编码
    labels_one_hot = tf.one_hot(labels, depth=batch_size)

    # 使用softmax交叉熵作为损失，直接对相似度矩阵和标签应用
    loss = tf.nn.softmax_cross_entropy_with_logits(labels=labels_one_hot, logits=similarity_matrix)

    # 计算批量损失的平均值
    loss = tf.reduce_mean(loss)

    return loss
def js_divergence_loss(x):
    # 假定x已经被归一化到[-1, 1]，先转换x到高斯分布的范围
    # 这里我们不转换x，因为我们假设它已经是在正确的范围
    # 计算x的均值和方差
    mean_x = tf.reduce_mean(x)
    variance_x = tf.reduce_mean(tf.square(x - mean_x))

    # 定义高斯分布的均值和方差
    mean_g = 0.0
    variance_g = 1

    # 计算均值和方差之间的差异作为损失
    mean_loss = tf.square(mean_x - mean_g)
    variance_loss = tf.square(variance_x - variance_g)

    # 组合损失
    loss = mean_loss + variance_loss
    return loss
def combined_loss(y_true, y_pred, user_vecs,user_vecs1,disturbance,gamma=0.3):
    # 计算原始的二元交叉熵损失
    bce = tf.keras.losses.BinaryCrossentropy()(y_true, y_pred)
    # 计算信息损失
    infoloss = infoNCE_loss(user_vecs, user_vecs1,temperature=0.1)
    kl=js_divergence_loss(disturbance)
    # 返回加权和的损失
    return 0.6*bce+gamma*infoloss+kl*0.2

class BERTPositionEmbedding(Layer):
    def __init__(self, max_position, embedding_dim, **kwargs):
        super(BERTPositionEmbedding, self).__init__(**kwargs)
        self.max_position = max_position
        self.embedding_dim = embedding_dim

    def build(self, input_shape):
        self.position_embeddings = self.add_weight(
            name="position_embeddings",
            shape=(self.max_position, self.embedding_dim),
            initializer="glorot_uniform",
            trainable=True,
        )
        super(BERTPositionEmbedding, self).build(input_shape)

    def call(self, inputs):
        seq_length = tf.shape(inputs)[1]
        position_ids = tf.range(seq_length, dtype=tf.int32)
        position_embeddings = tf.gather(self.position_embeddings, position_ids)

        # 获取批次大小
        batch_size = tf.shape(inputs)[0]
        # 为每个批次的每个序列重复位置嵌入
        position_embeddings = tf.expand_dims(position_embeddings, axis=0)
        position_embeddings = tf.tile(position_embeddings, [batch_size, 1, 1])

        return position_embeddings
def sampling(args):
    """重参数化技巧，用于从高斯分布采样"""
    z_mean, z_log_var = args
    batch = K.shape(z_mean)[0]
    dim = K.int_shape(z_mean)[1]
    epsilon = K.random_normal(shape=(batch, dim))
    return z_mean + K.exp(0.5 * z_log_var) * epsilon
def create_pe_model(config, model_config, News, word_embedding_matrix, entity_embedding_matrix, llmmatrix,seed):
    max_clicked_news = config['max_clicked_news']
    t = model_config['popularity_time']
    dim=400
    entity_embedding_layer = Embedding(entity_embedding_matrix.shape[0], entity_embedding_matrix.shape[1],
                                       weights=[entity_embedding_matrix], trainable=True)
    user_embedding_layer = Embedding(len(News.dg.user_index) + 1, 400, trainable=True)

    popularity_encoder = get_popularity_encoder(config, seed, t)
    news_encoder = get_news_encoder_co1(config, len(News.word_dict), word_embedding_matrix, entity_embedding_layer, llmmatrix,seed)

    popularity_fusion_encoder = popularity_fusion(config)

    news_input_length = int(news_encoder.input.shape[1])


    clicked_input = Input(shape=(max_clicked_news, news_input_length), dtype='int32')  #用户历史  # input_3
    uid = Input(shape=(1, ), dtype='int32')
    candidates = keras.Input((1 + config['np_ratio'], news_input_length), dtype='int32')    # input_5
    clicked_buckets = keras.Input((1 + config['np_ratio'], 35), dtype='float32')  # input_6
    news_time = keras.Input((1 + config['np_ratio'], ), dtype='float32')
    click_ctr = Input(shape=(max_clicked_news,), dtype='int32')

    reshaped_input = tf.reshape(clicked_input, [-1, news_input_length])
    user_vecs111 = news_encoder(reshaped_input)   # connected to input_3，用户浏览新闻编
    user_vecs = tf.reshape(user_vecs111, [-1, max_clicked_news, dim])
    uid_vecs = tf.keras.layers.Reshape((400,))(user_embedding_layer(uid))


    if config['user_encoder_name'] == 'popularity_user_modeling':
        popularity_embedding_layer = Embedding(200, dim, trainable=True)
        popularity_embedding = popularity_embedding_layer(click_ctr)
        seqlen = 50
        position_embedding_layer=BERTPositionEmbedding(seqlen, dim)
        position_embeddings = position_embedding_layer(user_vecs)

        popularity_dense = TimeDistributed(Dense(units=dim, activation='sigmoid',kernel_regularizer=tf.keras.regularizers.l2(0.01)))(popularity_embedding)
        #popularity_dense = TimeDistributed(LayerNormalization())(popularity_dense)  # 添加层归一化
        position_embeddings = TimeDistributed(Dense(units=dim, activation='sigmoid',kernel_regularizer=tf.keras.regularizers.l2(0.01)))(position_embeddings)
       # position_embeddings = TimeDistributed(LayerNormalization())(position_embeddings)  # 添加层归一化
        concatenated = Concatenate(axis=-1)([position_embeddings, popularity_dense])
       # concatenated = LayerNormalization()(concatenated)

        #concatenated = position_embeddings+popularity_dense


        # 使用TimeDistributed来保持每个时间步的输出维度
        disturbance = TimeDistributed(Dense(units=dim, activation="tanh"))(concatenated)
        disturbance = TimeDistributed(LayerNormalization())(disturbance)

        #user_vecs1=user_vecs+disturbance
        #SimGCL
        #random_noise = tf.random.uniform(tf.shape(user_vecs))
        #user_vecs1=user_vecs+ tf.sign(user_vecs) * tf.nn.l2_normalize(random_noise,axis=-1) * 0.1
        user_vecs1 = user_vecs +disturbance


        MHSA = Self_Attention(20, 20)
        user_vecs = MHSA([user_vecs, user_vecs, user_vecs])
        user_vecs1 = MHSA([user_vecs1, user_vecs1, user_vecs1])

        user_vec_query = keras.layers.Concatenate(axis=-1)([user_vecs, popularity_embedding])
        user_vec_query1 = keras.layers.Concatenate(axis=-1)([user_vecs1,popularity_embedding])

        user_vec = AttentivePoolingQKY(50, 2*dim, dim,0.2)([user_vec_query, user_vecs])
        user_vec1 = AttentivePoolingQKY(50, 2*dim, dim,0.1)([user_vec_query1, user_vecs])
    else:
        user_vecs = Self_Attention(20, 20)([user_vecs, user_vecs, user_vecs])  # connected to time_dis0
        user_vecs = Dropout(0.2)(user_vecs)
        user_vec = AttentivePooling(max_clicked_news, 400)(user_vecs)

    candidatesinput=tf.reshape(candidates, [-1,news_input_length])
    candidate_vecs = news_encoder(candidatesinput)
    candidate_vecs = tf.reshape(candidate_vecs, [-1,1 + config['np_ratio'],dim])


    rel_scores = keras.layers.Dot(axes=-1)([user_vec, candidate_vecs])#点击


    #新闻流行度编码
    news_times = tf.keras.layers.Reshape((1 + config['np_ratio'], 1,))(news_time)
    popularity_vec = keras.layers.Concatenate(axis=-1)([clicked_buckets, news_times])
    popularity_score = TimeDistributed(popularity_encoder)(popularity_vec)
    popularity_scores = tf.keras.layers.Reshape((1 + config['np_ratio'],))(popularity_score)
    #用户活跃度编码
    user_vec_input = keras.layers.Input((dim,), )
    activity_gate = Dense(128, activation='tanh')(user_vec_input)
    activity_gate = Dense(64)(activity_gate)
    activity_gate = Dense(1, activation='sigmoid')(activity_gate)
    activity_gate = keras.layers.Reshape((1,))(activity_gate)
    activity_gater = Model(user_vec_input, activity_gate)
    user_activtiy = activity_gater(user_vec)#用户活跃度

    scores = []
    rel_scores = keras.layers.Lambda(lambda x: 2 * x[0] * x[1])([rel_scores, user_activtiy])
    scores.append(rel_scores)
    bias_score = keras.layers.Lambda(lambda x: 2 * x[0] * (1 - x[1]))([popularity_scores, user_activtiy])
    scores.append(bias_score)
    scores = keras.layers.Add()(scores)#得分相加

    logits = keras.layers.Activation(keras.activations.softmax, name='recommend')(scores)
    model = Model([candidates, clicked_input, clicked_buckets, news_time, uid, click_ctr], [logits])
    model.compile(loss=lambda y_true, y_pred: combined_loss(y_true, y_pred, user_vec, user_vec1,disturbance),
                  optimizer=optimizers.Adam(learning_rate=0.0001, beta_1=0.9, beta_2=0.999, epsilon=1e-08),
                  metrics=[tf.keras.metrics.Accuracy()])

    user_encoder = Model([clicked_input, click_ctr], user_vec)
    return model, user_encoder, news_encoder, activity_gater, popularity_encoder, popularity_fusion_encoder


# categorical_crossentropy
    # BinaryCrossentropy
    # PairwiseLogisticLoss
    # metrics = [tf.keras.metrics.AUC(), tfr.keras.metrics.MRRMetric(), tfr.keras.metrics.NDCGMetric(topn=5),
    #            tfr.keras.metrics.NDCGMetric(topn=10)]
    # tf.keras.losses.CategoricalCrossentropy()         loss=tf.keras.losses.BinaryCrossentropy(),