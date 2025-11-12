#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
model.py (synchronized with user's CNN)

This mirrors the architecture used in the user's training script:
- Input: (window, n_channels, 1)
- Conv2D blocks with ReLU6 and L2 regularization
- Dense to (forecast_horizon * n_channels) then reshape to (forecast_horizon, n_channels)
"""

import tensorflow as tf
keras = tf.keras
layers = keras.layers

def build_flat_bounded_model(window: int, n_channels: int, forecast_horizon: int) -> keras.Model:
    ReLU6 = lambda name=None: layers.ReLU(max_value=6.0, name=name)
    model = keras.Sequential([
        layers.Input(shape=(window, n_channels, 1), name="input"),
        layers.Conv2D(16, (5,5), padding='same', kernel_regularizer=keras.regularizers.l2(1e-4), name="conv1"),
        ReLU6("relu1"),
        layers.MaxPooling2D(pool_size=(2, 2), padding='same', name="pool1"),

        layers.Conv2D(32, (3,3), padding='same', kernel_regularizer=keras.regularizers.l2(1e-4), name="conv2"),
        ReLU6("relu2"),
        layers.MaxPooling2D(pool_size=(2, 2), padding='same', name="pool2"),

        layers.Conv2D(64, (3,3), padding='same', kernel_regularizer=keras.regularizers.l2(1e-4), name="conv3"),
        ReLU6("relu3"),
        layers.MaxPooling2D(pool_size=(2, 2), padding='same', name="pool3"),

        layers.Conv2D(64, (1,1), padding='same', kernel_regularizer=keras.regularizers.l2(1e-4), name="conv4"),
        ReLU6("relu4"),

        layers.Flatten(name="flatten"),
        layers.Dense(64, name="fc1"),
        ReLU6("relu_fc1"),

        layers.Dense(forecast_horizon * n_channels, activation='linear', name="dense_out"),
        layers.Reshape((forecast_horizon, n_channels), name="reshape_out")
    ], name="akida_friendly_cnn_flat_relu6")
    return model

# Optional: F1 score for training compatibility (not needed when compile=False during evaluation)
import tensorflow.keras.backend as K
def f1_score(y_true, y_pred):
    y_pred = K.round(y_pred)
    tp = K.sum(K.cast(y_true * y_pred, 'float32'))
    fp = K.sum(K.cast((1 - y_true) * y_pred, 'float32'))
    fn = K.sum(K.cast(y_true * (1 - y_pred), 'float32'))
    precision = tp / (tp + fp + K.epsilon())
    recall = tp / (tp + fn + K.epsilon())
    return 2 * ((precision * recall) / (precision + recall + K.epsilon()))
