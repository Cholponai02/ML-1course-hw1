from utils import *
import tensorflow as tf
import os
import joblib
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error # НОВЫЙ ИМПОРТ
# from tensorflow.keras.callbacks import EarlyStopping # Можно добавить для улучшения
EarlyStopping = tf.keras.callbacks.EarlyStopping
import time
TRAIN = "../data/reacher3_train_1.csv"
TEST = "../data/reacher3_test_1.csv"

x_dim = 2
q_dim = 3
input_dim = x_dim + q_dim + x_dim  # 2 + 3 + 2 = 7
output_dim = q_dim                 # 3

print("Loading dataset Reacher3...")

X_train, Y_train = load_dataset(TRAIN, x_dim, q_dim)
X_test, Y_test = load_dataset(TEST, x_dim, q_dim)

print("Scaling...")

# Scaling (остается без изменений)
scaler_X = StandardScaler()
# scaler_Y = StandardScaler()

X_train = scaler_X.fit_transform(X_train)
# Y_train = scaler_Y.fit_transform(Y_train)

X_test = scaler_X.transform(X_test)
# Y_test = scaler_Y.transform(Y_test)

print("Building model...")

#model = build_model(input_dim, output_dim, loss_function='mae')
## Конфигурация I: Более широкая архитектура, MAE Loss
# model = build_model(input_dim, output_dim,
#                     layer_sizes=[256, 128, 64], # <-- Изменение
#                     loss_function='mae')

## Конфигурация J: Базовая архитектура, MAE Loss, СНИЖЕННЫЙ LR
# model = build_model(input_dim, output_dim,
#                     learning_rate=0.0001, # <-- КРИТИЧНОЕ ИЗМЕНЕНИЕ
#                     loss_function='mae')
# Конфигурация L: Средний LR, MAE Loss
# model = build_model(input_dim, output_dim,
#                     learning_rate=0.0005, # <-- Промежуточное значение
#                     loss_function='mae')
# Конфигурация K: Базовая архитектура, Huber Loss, LR=0.001
model = build_model(input_dim, output_dim,
                    learning_rate=0.001,
                    loss_function='huber')

model.summary()

#Настройка Early Stopping
early_stop_callback = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=1 # Полезно для отслеживания в консоли
)
callbacks = [early_stop_callback]

print("Training...")
start_time = time.time()
history = model.fit(
    X_train, Y_train,
    validation_data=(X_test, Y_test),
    epochs=100,
    batch_size=64,
    callbacks=callbacks # Активировать при использовании Early Stopping
)
end_time = time.time()
training_time_sec = end_time - start_time
training_time_min = training_time_sec / 60

print(f"\nTraining complete in: {training_time_min:.2f} minutes ({training_time_sec:.2f} seconds)")

# ⭐️ НОВЫЙ БЛОК: Расчет метрик на де-масштабированных данных ⭐️
print("\n--- Расчет метрик на де-масштабированных данных ---")

# 1. Сделать предсказания на масштабированных тестовых данных
Y_pred_scaled = model.predict(X_test)

# 2. Де-масштабировать истинные Y и предсказанные Y
Y_pred_descaled = Y_pred_scaled #scaler_Y.inverse_transform(Y_pred_scaled)
Y_true_descaled = Y_test #scaler_Y.inverse_transform(Y_test)

# 3. Рассчитать финальные метрики
r2 = r2_score(Y_true_descaled, Y_pred_descaled)
mse = mean_squared_error(Y_true_descaled, Y_pred_descaled)
mae = mean_absolute_error(Y_true_descaled, Y_pred_descaled)

print(f"R2 Score (Reacher3): {r2:.4f}")
print(f"MSE (De-scaled): {mse:.6f}")
print(f"MAE (De-scaled): {mae:.6f}")
print("---------------------------------------------------")


os.makedirs("../models", exist_ok=True)
model.save("../models/reacher3_model.h5")

joblib.dump(scaler_X, "../models/reacher3_scaler_X.gz")
# joblib.dump(scaler_Y, "../models/reacher3_scaler_Y.gz")

print("Reacher3 training complete!")
