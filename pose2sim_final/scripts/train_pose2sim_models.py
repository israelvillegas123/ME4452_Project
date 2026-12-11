## final-quality window datase: 7884 samples, 27 input features, 3 future-angle targets, source trial-identifiers to prevent train-test leakage
## final trial-separated model-comparison 

## split: 
# 1 - trials 2-7 for training 
# 2 - trial 8 for validation and MLP epoch selection 
# 3 - trial 9 - completely unseen final test trial 

## results: 
# - ridge regression is the best model on unseen trial 9 
# - improved mean RMSE from 24.72 for persistence to 17.63
# - MLP does not generealize as well as Ridge. mean RMSE is 19.98 
# - elbow prediction improved the most with ridge: 28.94 to 16.63 RMSE 
# MLP validation and weaker test performance indicate nonliner model overfitting is more sensitive to variation between trials 


## additional notes: 
# ridge tracks larger shoulder-flexion pattern and repeated elbow cycles better than persistence 
# mlp less stable around rapid changes and adds larger spikes 
# larger RMSE values are mainly driven by fast transitions and unusually large relative-angle range in held-out trial, not by complete loss of trajectory pattern 

# ridge regression as final deployment model 
# mlp as nonlinear/advanced method result 

from copy import deepcopy
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


INPUT_FILE = Path("pose2sim_ml_windows.csv")
OUTPUT_DIR = Path("pose2sim_model_results")

ANGLE_COLUMNS = [
    "shoulder_flexion",
    "shoulder_abduction",
    "elbow_flexion",
]

JOINT_LABELS = {
    "shoulder_flexion": "Shoulder flexion",
    "shoulder_abduction": "Shoulder abduction",
    "elbow_flexion": "Elbow flexion",
}

# Complete original recordings are kept separate.
# No segments from a source trial appear in more than one split.
TRAIN_TRIALS = [
    "arm_angles2",
    "arm_angles3",
    "arm_angles4",
    "arm_angles5",
    "arm_angles6",
    "arm_angles7",
]
VALIDATION_TRIALS = ["arm_angles8"]
TEST_TRIALS = ["arm_angles9"]

MAX_EPOCHS = 100
PATIENCE = 15
RANDOM_SEED = 42

OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(INPUT_FILE)

feature_columns = [
    f"{angle}_lag_{lag}_deg"
    for lag in range(8, -1, -1)
    for angle in ANGLE_COLUMNS
]

target_columns = [
    f"target_{angle}_deg"
    for angle in ANGLE_COLUMNS
]

train_df = df[df["source_trial"].isin(TRAIN_TRIALS)].copy()
validation_df = df[df["source_trial"].isin(VALIDATION_TRIALS)].copy()
test_df = df[df["source_trial"].isin(TEST_TRIALS)].copy()

if train_df.empty or validation_df.empty or test_df.empty:
    raise RuntimeError("One or more trial-separated splits are empty.")

print("\nTrial-separated split:")
print(f"Training:   {', '.join(TRAIN_TRIALS)} ({len(train_df)} windows)")
print(f"Validation: {', '.join(VALIDATION_TRIALS)} ({len(validation_df)} windows)")
print(f"Testing:    {', '.join(TEST_TRIALS)} ({len(test_df)} windows)")

X_train = train_df[feature_columns].to_numpy()
y_train = train_df[target_columns].to_numpy()

X_validation = validation_df[feature_columns].to_numpy()
y_validation = validation_df[target_columns].to_numpy()

X_test = test_df[feature_columns].to_numpy()
y_test = test_df[target_columns].to_numpy()


def metric_rows(model_name, subset, y_true, y_prediction):
    rows = []

    for joint_index, joint_name in enumerate(ANGLE_COLUMNS):
        errors = y_prediction[:, joint_index] - y_true[:, joint_index]

        rows.append({
            "subset": subset, 
            "model": model_name,
            "joint": JOINT_LABELS[joint_name],
            "mse_deg2": mean_squared_error(
                y_true[:, joint_index],
                y_prediction[:, joint_index],
            ),
            "rmse_deg": np.sqrt(mean_squared_error(
                y_true[:, joint_index],
                y_prediction[:, joint_index],
            )),
            "mae_deg": mean_absolute_error(
                y_true[:, joint_index],
                y_prediction[:, joint_index],
            ),
            "percent_within_10_deg": (
                np.mean(np.abs(errors) <= 10.0) * 100.0
            ),
            
        })

    return rows


# ---------- Persistence baseline ----------
# Predict that the future angle equals the current angle.
persistence_columns = [
    f"{angle}_lag_0_deg"
    for angle in ANGLE_COLUMNS
]

persistence_prediction = test_df[persistence_columns].to_numpy()
persistence_validation_prediction = (
    validation_df[persistence_columns].to_numpy()
)

# ---------- Ridge regression ----------
ridge_model = make_pipeline(
    StandardScaler(),
    Ridge(alpha=1.0),
)

ridge_model.fit(X_train, y_train)
ridge_prediction = ridge_model.predict(X_test)
ridge_validation_prediction = ridge_model.predict(X_validation)


# ---------- MLP with validation-selected epoch ----------
x_scaler = StandardScaler()
y_scaler = StandardScaler()

X_train_scaled = x_scaler.fit_transform(X_train)
X_validation_scaled = x_scaler.transform(X_validation)
X_test_scaled = x_scaler.transform(X_test)

y_train_scaled = y_scaler.fit_transform(y_train)

mlp = MLPRegressor(
    hidden_layer_sizes=(32, 16),
    activation="relu",
    solver="adam",
    alpha=0.0001,
    batch_size=64,
    learning_rate_init=0.001,
    max_iter=1,
    warm_start=True,
    shuffle=True,
    random_state=RANDOM_SEED,
)

best_mlp = None
best_validation_mse = np.inf
best_epoch = None
epochs_without_improvement = 0
validation_losses = []

warnings.filterwarnings("ignore", category=ConvergenceWarning)

for epoch in range(1, MAX_EPOCHS + 1):
    mlp.fit(X_train_scaled, y_train_scaled)

    validation_prediction_scaled = mlp.predict(X_validation_scaled)
    validation_prediction = y_scaler.inverse_transform(
        validation_prediction_scaled
    )

    validation_mse = mean_squared_error(
        y_validation,
        validation_prediction,
    )
    validation_losses.append(validation_mse)

    if validation_mse < best_validation_mse:
        best_validation_mse = validation_mse
        best_epoch = epoch
        best_mlp = deepcopy(mlp)
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        break

mlp_prediction_scaled = best_mlp.predict(X_test_scaled)
mlp_prediction = y_scaler.inverse_transform(mlp_prediction_scaled)
mlp_validation_prediction_scaled = best_mlp.predict(X_validation_scaled)
mlp_validation_prediction = y_scaler.inverse_transform(
    mlp_validation_prediction_scaled
)

print(f"\nMLP selected epoch: {best_epoch}")
print(f"Best validation MSE: {best_validation_mse:.4f} deg²")


# ---------- Metrics ----------
validation_metric_rows = []
validation_metric_rows.extend(
    metric_rows(
        "Persistence baseline",
        "Validation",
        y_validation,
        persistence_validation_prediction,
    )
)
validation_metric_rows.extend(
    metric_rows(
        "Ridge regression",
        "Validation",
        y_validation,
        ridge_validation_prediction,
    )
)
validation_metric_rows.extend(
    metric_rows(
        "MLP (27-32-16-3)",
        "Validation",
        y_validation,
        mlp_validation_prediction,
    )
)

validation_metrics_df = pd.DataFrame(validation_metric_rows)
validation_metrics_df.to_csv(
    OUTPUT_DIR / "validation_metrics_by_joint.csv",
    index=False,
)

validation_mean_metrics = (
    validation_metrics_df
    .groupby("model", as_index=False)[
        ["mse_deg2", "rmse_deg", "mae_deg", "percent_within_10_deg"]
    ]
    .mean()
    .sort_values("rmse_deg")
)

validation_mean_metrics.to_csv(
    OUTPUT_DIR / "mean_validation_metrics.csv",
    index=False,
)

print("\nValidation metrics by joint:")
print(validation_metrics_df.to_string(index=False))

print("\nMean validation metrics:")
print(validation_mean_metrics.to_string(index=False))


all_metric_rows = []
all_metric_rows.extend(
    metric_rows(
        "Persistence baseline",
        "Testing",
        y_test,
        persistence_prediction,
    )
)
all_metric_rows.extend(
    metric_rows(
        "Ridge regression",
        "Testing",
        y_test,
        ridge_prediction,
    )
)
all_metric_rows.extend(
    metric_rows(
        "MLP (27-32-16-3)",
        "Testing",
        y_test,
        mlp_prediction,
    )
)
metrics_df = pd.DataFrame(all_metric_rows)
metrics_df.to_csv(OUTPUT_DIR / "test_metrics_by_joint.csv", index=False)

mean_metrics = (
    metrics_df
    .groupby("model", as_index=False)[
        ["mse_deg2", "rmse_deg", "mae_deg", "percent_within_10_deg"]
    ]
    .mean()
    .sort_values("rmse_deg")
)

mean_metrics.to_csv(OUTPUT_DIR / "mean_test_metrics.csv", index=False)

print("\nTest metrics by joint:")
print(metrics_df.to_string(index=False))

print("\nMean test metrics:")
print(mean_metrics.to_string(index=False))


# ---------- Save test predictions ----------
prediction_df = test_df[
    ["source_trial", "segment_id", "current_time_s", "target_time_s"]
].copy()

for joint_index, joint_name in enumerate(ANGLE_COLUMNS):
    prediction_df[f"actual_{joint_name}_deg"] = y_test[:, joint_index]
    prediction_df[f"persistence_{joint_name}_deg"] = (
        persistence_prediction[:, joint_index]
    )
    prediction_df[f"ridge_{joint_name}_deg"] = ridge_prediction[:, joint_index]
    prediction_df[f"mlp_{joint_name}_deg"] = mlp_prediction[:, joint_index]

prediction_df.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False,
)


# ---------- Plot 1: validation loss ----------
fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
ax.plot(
    range(1, len(validation_losses) + 1),
    validation_losses,
    linewidth=2,
)
ax.axvline(
    best_epoch,
    color="black",
    linestyle="--",
    label=f"Selected epoch: {best_epoch}",
)
ax.set_title("MLP validation loss during training")
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation MSE (deg²)")
ax.legend()
ax.grid(alpha=0.3)
fig.savefig(OUTPUT_DIR / "mlp_validation_loss.png", dpi=250)
plt.close(fig)


# ---------- Plot 2: test RMSE comparison ----------
rmse_pivot = (
    metrics_df
    .pivot(index="joint", columns="model", values="rmse_deg")
    .reindex([
        "Shoulder flexion",
        "Shoulder abduction",
        "Elbow flexion",
    ])
)

fig, ax = plt.subplots(figsize=(8.2, 4.8), constrained_layout=True)
rmse_pivot.plot(kind="bar", ax=ax)
ax.set_title("Trial-separated test error by model")
ax.set_xlabel("")
ax.set_ylabel("Test RMSE (deg)")
ax.grid(axis="y", alpha=0.3)
ax.legend(title="Model")
fig.savefig(OUTPUT_DIR / "test_rmse_by_model.png", dpi=250)
plt.close(fig)


# ---------- Plot 3: predictions on the held-out trial ----------
for joint_name in ANGLE_COLUMNS:
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)

    ax.plot(
        prediction_df["target_time_s"],
        prediction_df[f"actual_{joint_name}_deg"],
        color="black",
        linewidth=2.2,
        label="Actual",
    )
    ax.plot(
        prediction_df["target_time_s"],
        prediction_df[f"persistence_{joint_name}_deg"],
        linewidth=1.2,
        label="Persistence",
    )
    ax.plot(
        prediction_df["target_time_s"],
        prediction_df[f"ridge_{joint_name}_deg"],
        linewidth=1.5,
        label="Ridge",
    )
    ax.plot(
        prediction_df["target_time_s"],
        prediction_df[f"mlp_{joint_name}_deg"],
        linewidth=1.5,
        label="MLP",
    )

    ax.set_title(
        f"Held-out trial prediction: {JOINT_LABELS[joint_name]}"
    )
    ax.set_xlabel("Time within segment (s)")
    ax.set_ylabel("Relative angle (deg)")
    ax.legend(ncol=4)
    ax.grid(alpha=0.3)

    fig.savefig(
        OUTPUT_DIR / f"held_out_{joint_name}_prediction.png",
        dpi=250,
    )
    plt.close(fig)

print(f"\nSaved all outputs in: {OUTPUT_DIR}")