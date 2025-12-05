from utils import *
import tensorflow as tf
import os
import joblib

TRAIN = "../data/reacher6_train_1.csv"
TEST = "../data/reacher6_test_1.csv"

# Dimensions
x_dim = 3    # EE position
q_dim = 6    # joint angles
input_dim = x_dim + q_dim + x_dim   # 3 + 6 + 3 = 12
output_dim = q_dim                  # 6

print("Loading dataset Reacher6...")

X_train, Y_train = load_dataset(TRAIN, x_dim, q_dim)
X_test, Y_test = load_dataset(TEST, x_dim, q_dim)

print("Scaling...")

scaler_X = StandardScaler()
scaler_Y = StandardScaler()

X_train = scaler_X.fit_transform(X_train)
Y_train = scaler_Y.fit_transform(Y_train)

X_test = scaler_X.transform(X_test)
Y_test = scaler_Y.transform(Y_test)

print("Building model...")

model = build_model(input_dim, output_dim)
model.summary()

print("Training...")

history = model.fit(
    X_train, Y_train,
    validation_data=(X_test, Y_test),
    epochs=50,
    batch_size=64
)

print("Saving model...")

os.makedirs("../models", exist_ok=True)
model.save("../models/reacher6_model.h5")

joblib.dump(scaler_X, "../models/reacher6_scaler_X.gz")
joblib.dump(scaler_Y, "../models/reacher6_scaler_Y.gz")

print("Reacher6 training complete!")
