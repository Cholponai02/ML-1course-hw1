import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf


def load_dataset(path, x_dim, q_dim):
    df = pd.read_csv(path)

    # x = первые x_dim колонок
    # q = следующие q_dim
    # dx = следующие x_dim
    # dq = последние q_dim

    X = df.iloc[:, 0:x_dim + q_dim + x_dim].values
    Y = df.iloc[:, x_dim + q_dim + x_dim:].values

    return X, Y


def build_model(input_dim, output_dim, layer_sizes=[128, 128, 64], learning_rate=0.001, loss_function='mse'):
    model = tf.keras.Sequential()

    # Добавление первого слоя с input_shape
    model.add(tf.keras.layers.Dense(layer_sizes[0], activation='relu', input_shape=(input_dim,)))

    # Добавление остальных скрытых слоев
    for size in layer_sizes[1:]:
        model.add(tf.keras.layers.Dense(size, activation='relu'))

    # Выходной слой
    model.add(tf.keras.layers.Dense(output_dim))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss_function,
        metrics=['mae']
    )
    return model