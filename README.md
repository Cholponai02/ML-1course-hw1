# 🤖 Machine Learning Project: Inverse Kinematics Approximation using MLP

This repository contains the code and results for an academic machine learning project focused on solving the **Inverse Kinematics (IK)** problem for a series of robotic manipulators.

## 🌟 Project Theme and Objective

This project is situated in the domain of **Deep Learning Regression** applied to robotics control.

### Theme and Goal

The primary goal was to develop and train a **Multi-Layer Perceptron (MLP)** model to approximate the IK function. This function predicts the required joint displacement ($\mathbf{dq}$) needed to achieve a desired End-Effector (EE) displacement ($\mathbf{dx}$), without relying on the robot's explicit analytical model.

$$
f(\mathbf{x}, \mathbf{q}, \mathbf{dx}) = \mathbf{dq}
$$

The target was to achieve an **$R^2$ Score > 0.90** on the test data to ensure reliable control performance.

---

## ⚙️ Technical Details and Methodology

### 1. Datasets Analyzed

The project analyzed three distinct datasets representing robots of varying complexity:

| Robot | DOF (Degrees of Freedom) | Input Space | Output Space |
| :---: | :---: | :---: | :---: |
| **Reacher3** | 3 | $\mathbb{R}^7$ | $\mathbb{R}^3$ |
| **Reacher4** | 4 | $\mathbb{R}^{10}$ | $\mathbb{R}^4$ |
| **Reacher6** | 6 | $\mathbb{R}^{12}$ | $\mathbb{R}^6$ |

### 2. Model Architecture and Training

A standard **MLP** architecture was employed, with an extensive hyperparameter search conducted to maximize the $R^2$ score across all three robots.

* **Model:** Multi-Layer Perceptron (Dense Layers).
* **Optimizer:** **Adam**.
* **Loss Function:** **Huber Loss** (selected as optimal for its robustness against potential outliers and noise compared to MSE).
* **Preprocessing:** Input features ($\mathbf{X}$) were scaled using `StandardScaler`. A key finding was that scaling the target variable ($\mathbf{Y}=\mathbf{dq}$) **significantly degraded performance**, so it was disabled.
* **Regularization:** **Early Stopping** was used to prevent overfitting.

---

## 📈 Key Results and Conclusions

The experiments revealed a **fundamental limitation** of the static MLP model for this high-precision task.

| Robot | Best $R^2$ Score | Optimal Configuration |
| :---: | :---: | :---: |
| **Reacher3 (3-DOF)** | **0.7032** | Huber Loss (Base Architecture) |
| **Reacher4 (4-DOF)** | **0.6443** | Huber Loss (Deeper Architecture) |
| **Reacher6 (6-DOF)** | **0.4393** | MSE Loss (Wider Architecture) |

### Main Analytical Conclusion

1.  **Failure to Meet Target:** The goal of $R^2 > 0.90$ was **not achieved** for any robot.
2.  **Inverse Relationship:** Model performance was **inversely proportional** to the robot's DOF: $R^2(\text{R3}) > R^2(\text{R4}) > R^2(\text{R6})$.
3.  **Future Work Implication:** The results strongly suggest that the MLP is insufficient due to its inability to handle the high non-linearity, joint redundancy, and **lack of temporal context** inherent in the Inverse Kinematics problem. Future attempts should utilize sequence models (like RNN/LSTM).

---

## 🚀 Running the Project

### Requirements

Install the necessary Python dependencies:
```bash
pip install tensorflow keras scikit-learn numpy joblib
```
## Run the training script
To train the model for a specific robot, run the corresponding Python script depending on the desired DOF:

### For Reacher3 (3-DOF robot)
```bash
python train_reacher3.py
```
### For Reacher4 (4-DOF robot)
```bash
python train_reacher4.py
```
### For Reacher6 (6-DOF robot)
```bash
python train_reacher6.py
```
