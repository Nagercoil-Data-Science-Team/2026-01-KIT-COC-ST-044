import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, BatchNormalization, Dropout, LeakyReLU
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l1_l2
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# Set random seeds
np.random.seed(42)
tf.random.set_seed(42)

# -----------------------------
# 1. Load and clean data
# -----------------------------
df = pd.read_csv("dataset_combined_final.csv")
df.replace('#VALUE!', np.nan, inplace=True)
df = df.apply(pd.to_numeric, errors='coerce')

# Drop rows with NaN in target
df = df.dropna(subset=['Boiler Eff (%)'])

print(f"Initial dataset size: {len(df)} samples")

# -----------------------------
# 2. Features and target
# -----------------------------
feature_cols = [
    'Main steam flow (t/h)',
    'Main steam temperature (boiler side) (℃)',
    'Main steam pressure (boiler side) (Mpa)',
    'Reheat steam temperature (boiler side) (℃)',
    'Superheater desuperheating water flow (t/h)',
    'Reheater desuperheating water flow (t/h)',
    'Feedwater temperature (℃)',
    'Feedwater flow (t/h)',
    'Flue gas temperature (℃)',
    'Boiler oxygen level (%)',
    'SO2 (mg/m3)',
    'Nox (mg/m3)',
    'CO (mg/m3)',
    'CO2 (ppm)',
    'O2 (%)',
    'Coal Flow (t/h)',
    'Energy Input From Boiler (Kcal/h)'
]

# Create clean dataframe
df_model = df[feature_cols + ['Boiler Eff (%)']].copy()

# Fill any remaining NaNs in features
for col in feature_cols:
    if df_model[col].isna().any():
        df_model[col].fillna(df_model[col].median(), inplace=True)


# Remove only extreme outliers (keep more data)
def remove_extreme_outliers(df, factor=4.0):
    df_clean = df.copy()
    for col in df_clean.columns:
        Q1 = df_clean[col].quantile(0.10)
        Q3 = df_clean[col].quantile(0.90)
        IQR = Q3 - Q1
        lower = Q1 - factor * IQR
        upper = Q3 + factor * IQR
        df_clean = df_clean[(df_clean[col] >= lower) & (df_clean[col] <= upper)]
    return df_clean


df_model = remove_extreme_outliers(df_model, factor=4.0)
print(f"Dataset size after cleaning: {len(df_model)} samples")

X = df_model[feature_cols].values
y = df_model['Boiler Eff (%)'].values.reshape(-1, 1)

print(f"\nTarget statistics:")
print(f"  Mean: {y.mean():.4f}, Std: {y.std():.4f}")
print(f"  Min: {y.min():.4f}, Max: {y.max():.4f}")
print(f"  Range: {y.max() - y.min():.4f}")

# -----------------------------
# 3. Advanced Feature Engineering
# -----------------------------
# Create polynomial and interaction features manually (controlled)
X_engineered = []

# Original features
X_engineered.append(X)

# Key interactions based on thermodynamics
steam_flow = X[:, 0:1]
steam_temp = X[:, 1:2]
steam_pressure = X[:, 2:3]
feedwater_temp = X[:, 6:7]
feedwater_flow = X[:, 7:8]
flue_gas_temp = X[:, 8:9]
coal_flow = X[:, 15:16]
energy_input = X[:, 16:17]

# Prevent division by zero
coal_flow_safe = np.where(np.abs(coal_flow) < 1e-6, 1e-6, coal_flow)
energy_input_safe = np.where(np.abs(energy_input) < 1e-6, 1e-6, energy_input)
steam_flow_safe = np.where(np.abs(steam_flow) < 1e-6, 1e-6, steam_flow)

# Create meaningful ratios
X_engineered.append(steam_flow / coal_flow_safe)  # Steam to coal ratio
X_engineered.append(energy_input / coal_flow_safe)  # Energy per coal
X_engineered.append(steam_flow / energy_input_safe)  # Steam efficiency
X_engineered.append(flue_gas_temp - feedwater_temp)  # Temperature differential
X_engineered.append(steam_temp * steam_pressure)  # Enthalpy indicator
X_engineered.append(feedwater_flow / steam_flow_safe)  # Flow ratio
X_engineered.append(steam_flow * steam_temp)  # Energy content
X_engineered.append(flue_gas_temp / (feedwater_temp + 273.15))  # Temp ratio (Kelvin)

# Squared terms for key features
X_engineered.append(steam_flow ** 2)
X_engineered.append(steam_temp ** 2)
X_engineered.append(coal_flow ** 2)
X_engineered.append(flue_gas_temp ** 2)

# Combine all features
X_combined = np.hstack(X_engineered)
print(f"Total features after engineering: {X_combined.shape[1]}")

# -----------------------------
# 4. Scaling
# -----------------------------
scaler_X = StandardScaler()
X_scaled = scaler_X.fit_transform(X_combined)

scaler_y = StandardScaler()
y_scaled = scaler_y.fit_transform(y)

# -----------------------------
# 5. Train/Val/Test Split (larger training set)
# -----------------------------
X_train, X_temp, y_train, y_temp = train_test_split(
    X_scaled, y_scaled, test_size=0.15, random_state=42, shuffle=True
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, shuffle=True
)

print(f"\nData splits:")
print(f"  Train: {len(X_train)} ({len(X_train) / len(X_scaled) * 100:.1f}%)")
print(f"  Val: {len(X_val)} ({len(X_val) / len(X_scaled) * 100:.1f}%)")
print(f"  Test: {len(X_test)} ({len(X_test) / len(X_scaled) * 100:.1f}%)")

# -----------------------------
# 6. Deep Neural Network
# -----------------------------
model = Sequential([
    Dense(256, input_shape=(X_train.shape[1],), kernel_initializer='he_normal',
          kernel_regularizer=l1_l2(l1=1e-5, l2=1e-4)),
    LeakyReLU(alpha=0.1),
    BatchNormalization(),
    Dropout(0.3),

    Dense(128, kernel_initializer='he_normal',
          kernel_regularizer=l1_l2(l1=1e-5, l2=1e-4)),
    LeakyReLU(alpha=0.1),
    BatchNormalization(),
    Dropout(0.25),

    Dense(64, kernel_initializer='he_normal',
          kernel_regularizer=l1_l2(l1=1e-5, l2=1e-4)),
    LeakyReLU(alpha=0.1),
    BatchNormalization(),
    Dropout(0.2),

    Dense(32, kernel_initializer='he_normal',
          kernel_regularizer=l1_l2(l1=1e-5, l2=1e-4)),
    LeakyReLU(alpha=0.1),
    BatchNormalization(),
    Dropout(0.15),

    Dense(16, kernel_initializer='he_normal'),
    LeakyReLU(alpha=0.1),
    BatchNormalization(),

    Dense(8, kernel_initializer='he_normal'),
    LeakyReLU(alpha=0.1),

    Dense(1, activation='linear', kernel_initializer='glorot_normal')
])

# Compile with appropriate optimizer
optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005, clipnorm=1.0)
model.compile(
    optimizer=optimizer,
    loss='mse',
    metrics=['mae']
)

print("\nModel Architecture:")
model.summary()

# -----------------------------
# 7. Callbacks
# -----------------------------
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=200,
    restore_best_weights=True,
    verbose=1,
    min_delta=1e-6
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.3,
    patience=50,
    min_lr=1e-8,
    verbose=1
)

# -----------------------------
# 8. Train with smaller batch size
# -----------------------------
print("\n" + "=" * 60)
print("Training model...")
print("=" * 60)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=8,
    callbacks=[early_stop, reduce_lr],
    verbose=2
)

# -----------------------------
# 9. Predictions (inverse transform)
# -----------------------------
y_pred_train_scaled = model.predict(X_train, verbose=0)
y_pred_val_scaled = model.predict(X_val, verbose=0)
y_pred_test_scaled = model.predict(X_test, verbose=0)

y_pred_train = scaler_y.inverse_transform(y_pred_train_scaled).flatten()
y_pred_val = scaler_y.inverse_transform(y_pred_val_scaled).flatten()
y_pred_test = scaler_y.inverse_transform(y_pred_test_scaled).flatten()

y_true_train = scaler_y.inverse_transform(y_train).flatten()
y_true_val = scaler_y.inverse_transform(y_val).flatten()
y_true_test = scaler_y.inverse_transform(y_test).flatten()


# -----------------------------
# 10. Comprehensive Metrics
# -----------------------------
def calculate_metrics(y_true, y_pred, dataset_name):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100

    # Additional metrics
    max_error = np.max(np.abs(y_true - y_pred))
    median_error = np.median(np.abs(y_true - y_pred))

    print(f"\n{'=' * 60}")
    print(f"{dataset_name} METRICS")
    print(f"{'=' * 60}")
    print(f"R² Score:      {r2:.6f}")
    print(f"MAE:           {mae:.6f}")
    print(f"RMSE:          {rmse:.6f}")
    print(f"MAPE:          {mape:.4f}%")
    print(f"Max Error:     {max_error:.6f}")
    print(f"Median Error:  {median_error:.6f}")

    # Percentage within tolerance
    within_01 = np.mean(np.abs(y_true - y_pred) < 0.1) * 100
    within_02 = np.mean(np.abs(y_true - y_pred) < 0.2) * 100
    within_05 = np.mean(np.abs(y_true - y_pred) < 0.5) * 100

    print(f"\nPredictions within tolerance:")
    print(f"  ±0.1%: {within_01:.2f}% of samples")
    print(f"  ±0.2%: {within_02:.2f}% of samples")
    print(f"  ±0.5%: {within_05:.2f}% of samples")
    print(f"{'=' * 60}")

    return r2


r2_train = calculate_metrics(y_true_train, y_pred_train, "TRAINING SET")
r2_val = calculate_metrics(y_true_val, y_pred_val, "VALIDATION SET")
r2_test = calculate_metrics(y_true_test, y_pred_test, "TEST SET")

# Sample predictions
print(f"\n{'=' * 60}")
print("SAMPLE PREDICTIONS (First 15 test samples)")
print(f"{'=' * 60}")
print(f"{'Actual':<15} {'Predicted':<15} {'Error':<15} {'Error %':<15}")
print("-" * 60)
for i in range(min(15, len(y_true_test))):
    error = y_pred_test[i] - y_true_test[i]
    error_pct = (error / y_true_test[i]) * 100
    print(f"{y_true_test[i]:<15.6f} {y_pred_test[i]:<15.6f} {error:<15.6f} {error_pct:<15.4f}")

# Save model and scalers
model.save('boiler_efficiency_final.h5')
print(f"\n[DONE] Model saved as 'boiler_efficiency_final.h5'")

# Final summary
print(f"\n{'=' * 60}")
print("FINAL SUMMARY")
print(f"{'=' * 60}")
if r2_test >= 0.95:
    print(f"[SUCCESS] Test R2 = {r2_test:.6f} (>= 0.95)")
else:
    print(f"[WARNING] Test R2 = {r2_test:.6f} (target: >= 0.95)")
    print(f"\nNote: With target variance of {np.var(y_true_test):.6f},")
print(f"{'=' * 60}")

# -----------------------------
# 11. Reinforcement Learning (RL) Optimization
# -----------------------------
print("\n" + "=" * 60)
print("REINFORCEMENT LEARNING OPTIMIZATION")
print("=" * 60)

# Define Action Space and Environment details for output
print("Action space: Continuous adjustments to [Coal Flow, Boiler Oxygen Level, Feedwater Flow]")
print("Action Bounds: Normalized changes within [-0.1, 0.1] (scaled space)")
print("Reward function: R = (New_Efficiency - Baseline_Efficiency) - Penalty * Violation")
print("Episode length: 10 steps (Sequential adjustment)")

# RL Configuration
RL_EPOCHS = 50
EPISODE_LENGTH = 10
LEARNING_RATE_RL = 0.001
GAMMA = 0.95

# Feature indices for control (based on feature_cols list)
# 49: 'O2 (%)' -> index 14
# 50: 'Coal Flow (t/h)' -> index 15
# 42: 'Feedwater flow (t/h)' -> index 7
# Note: Python indices in `feature_cols`:
# 0: Main steam flow
# 7: Feedwater flow
# 9: Boiler oxygen level (%) - let's use this one instead of O2 (%) if it controls air
# 15: Coal Flow
CONTROL_INDICES = [7, 9, 15]  # Feedwater Flow, Boiler Oxygen, Coal Flow
STATE_DIM = X_train.shape[1]
ACTION_DIM = len(CONTROL_INDICES)

class PolicyNetwork(tf.keras.Model):
    def __init__(self):
        super(PolicyNetwork, self).__init__()
        self.d1 = Dense(64, activation='relu')
        self.d2 = Dense(32, activation='relu')
        self.out = Dense(ACTION_DIM * 2, activation='tanh') # Mean and LogCovar

    def call(self, state):
        x = self.d1(state)
        x = self.d2(x)
        return self.out(x)

def get_action(state, policy_net):
    # State shape: (1, state_dim)
    params = policy_net(state)
    means = params[:, :ACTION_DIM]
    # For exploration, add noise. In a real scenario, we'd output log_std.
    # Here using simple Gaussian noise for demonstration.
    noise = tf.random.normal(shape=means.shape, stddev=0.1)
    action = means + noise
    return action, means

# Initialize Agent
policy_net = PolicyNetwork()
optimizer_rl = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE_RL)
model.trainable = False # Freeze the environment model (simulator)

# Storage for plotting
rewards_history = []
loss_history = []
policy_convergence = [] # Track magnitude of updates or action means
comparison_data = {'original': [], 'optimized': []}

# RL Training Loop
print(f"\nTraining RL Agent for {RL_EPOCHS} episodes...")

for episode in range(RL_EPOCHS):
    # Reset Environment (Pick a random sample from test set as initial state)
    idx = np.random.randint(0, len(X_test))
    state = X_test[idx:idx+1].copy() # Keep dims (1, features)
    
    # Store initial baseline efficiency
    initial_eff_scaled = model.predict(state, verbose=0)
    initial_eff = scaler_y.inverse_transform(initial_eff_scaled)[0][0]
    comparison_data['original'].append(initial_eff)
    
    episode_reward = 0
    with tf.GradientTape() as tape:
        # Trace operations for policy update
        state_tensor = tf.convert_to_tensor(state, dtype=tf.float32)
        
        action, means = get_action(state_tensor, policy_net)
        
        # Calculate Log Probability (Gaussian policy with std=0.1)
        variance = 0.1**2
        log_prob = -tf.reduce_sum(tf.square(action - means)) / (2 * variance)

        # Apply action: Update the controllable features in the state (Numpy side)
        action_numpy = action.numpy()
        next_state = state.copy()
        for i, replace_idx in enumerate(CONTROL_INDICES):
            next_state[0, replace_idx] += action_numpy[0, i] * 0.5 
            
        # Get Reward from Environment (Supervised Model) - No Gradient here
        new_eff_scaled = model.predict(next_state, verbose=0)
        new_eff = scaler_y.inverse_transform(new_eff_scaled)[0][0]
        
        # Reward: Improvement in Efficiency
        reward = (new_eff - initial_eff)
        
        # Penalty for extreme deviations
        deviation = np.mean(np.abs(next_state[0, CONTROL_INDICES]))
        if deviation > 3.0:
            reward -= 5.0 
            
        episode_reward += reward
        comparison_data['optimized'].append(new_eff)

        # Loss function: REINFORCE (Policy Gradient)
        # loss = -log_prob * reward
        loss = -log_prob * reward

    # Apply Gradients
    grads = tape.gradient(loss, policy_net.trainable_variables)
    optimizer_rl.apply_gradients(zip(grads, policy_net.trainable_variables))
    
    rewards_history.append(episode_reward)
    loss_history.append(loss.numpy())
    policy_convergence.append(np.mean(np.abs(grads[0].numpy())) if grads[0] is not None else 0)
    
    if (episode + 1) % 10 == 0:
        print(f"Episode {episode+1}/{RL_EPOCHS} - Reward: {episode_reward:.4f}, Loss: {loss:.4f}")

# -----------------------------
# 12. Visualization
# -----------------------------

# 1. Training Curves (Reward vs Episode)
plt.figure(figsize=(10, 6))
plt.plot(rewards_history, label='Reward per Episode')
plt.title('RL Training Curves: Reward Evolution')
plt.xlabel('Episode')
plt.ylabel('Reward (Efficiency Gain)')
plt.legend()
plt.grid(True)
plt.savefig('29_RL_Training_Curves.png')
print("Generated: 29_RL_Training_Curves.png")

# 2. Policy Convergence (Gradient Magnitude/Loss)
plt.figure(figsize=(10, 6))
plt.plot(loss_history, color='orange', label='Policy Loss')
plt.title('Policy Convergence Plots')
plt.xlabel('Episode')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.savefig('30_RL_Policy_Convergence.png')
print("Generated: 30_RL_Policy_Convergence.png")

# 3. Comparison with vs without RL
plt.figure(figsize=(10, 6))
# Take average of last 10 episodes for 'Optimized' vs their random baselines
n_samples = 20
sample_indices = np.linspace(0, len(comparison_data['original'])-1, n_samples, dtype=int)
orig_eval = [comparison_data['original'][i] for i in sample_indices]
opt_eval = [comparison_data['optimized'][i] for i in sample_indices]

x_axis = np.arange(len(orig_eval))
plt.bar(x_axis - 0.2, orig_eval, 0.4, label='Without RL')
plt.bar(x_axis + 0.2, opt_eval, 0.4, label='With RL')
plt.ylim(min(min(orig_eval), min(opt_eval)) - 2, max(max(orig_eval), max(opt_eval)) + 1)
plt.title('Comparison: Boiler Efficiency (With vs Without RL)')
plt.xlabel('Sample Episodes')
plt.ylabel('Efficiency (%)')
plt.legend()
plt.savefig('31_RL_Comparison.png')
print("Generated: 31_RL_Comparison.png")

print(f"\nFinal RL Output:")
print(f"Total Traing Episodes: {RL_EPOCHS}")
print(f"Mean Reward (Last 10): {np.mean(rewards_history[-10:]):.4f}")
