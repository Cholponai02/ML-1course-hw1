from utils import *
import tensorflow as tf
import os

TRAIN = "../data/reacher3_train_1.csv"
TEST = "../data/reacher3_test_1.csv"

x_dim = 2
q_dim = 3
input_dim = x_dim + q_dim + x_dim  # 2 + 3 + 2 = 7
output_dim = q_dim                 # 3

X_train, Y_train = load_dataset(TRAIN, x_dim, q_dim)
X_test, Y_test = load_dataset(TEST, x_dim, q_dim)

# scaling
scaler_X = StandardScaler()
scaler_Y = StandardScaler()

X_train = scaler_X.fit_transform(X_train)
Y_train = scaler_Y.fit_transform(Y_train)

X_test = scaler_X.transform(X_test)
Y_test = scaler_Y.transform(Y_test)

model = build_model(input_dim, output_dim)
model.summary()

history = model.fit(
    X_train, Y_train,
    validation_data=(X_test, Y_test),
    epochs=50,
    batch_size=64
)

os.makedirs("../models", exist_ok=True)
model.save("../models/reacher3_model.h5")

import joblib
joblib.dump(scaler_X, "../models/reacher3_scaler_X.gz")
joblib.dump(scaler_Y, "../models/reacher3_scaler_Y.gz")
