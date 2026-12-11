# good data set from https://github.com/Pa-Sto/kilterboardie/tree/main

from pathlib import Path
import json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    confusion_matrix,
    classification_report,
    f1_score
)
from sklearn.ensemble import RandomForestClassifier
from time import perf_counter

from utilities import (
    load_kilter_dataset_sparse,
    feed_forward_saver_batch,
    create_layers_batch,
    relu,
    relu_derivative,
    sigmoid,
    sigmoid_derivative,
    leaky_relu,
    leaky_relu_derivative,
    softmax,
    train_neural_network,
    get_best_metrics,
    selection_key
    )

from plot_generator import (
    plt_learning_curves,
    plt_activation_architecture_heatmaps,
    plt_confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR_0 = RESULTS_DIR / "part_0"
RESULTS_DIR_1 = RESULTS_DIR / "part_1"
RESULTS_DIR_2 = RESULTS_DIR / "part_2"
RESULTS_DIR_3 = RESULTS_DIR / "part_3"
RESULTS_DIR_4 = RESULTS_DIR / "part_4"
RESULTS_DIR_5 = RESULTS_DIR / "part_5"
RESULTS_DIR_6 = RESULTS_DIR / "part_6"
RESULTS_DIR_7 = RESULTS_DIR / "part_7"
RESULTS_DIR_8 = RESULTS_DIR / "part_8"
RESULTS_DIR_9 = RESULTS_DIR / "part_9"

# ============================================================
# Load and prepare the dataset
# ============================================================

# Load and prepare Kilter Board dataset
DATA_DIR = PROJECT_ROOT / "data"

print("-------------------------------------------------------------------------------")
print(" LOADING KILTER-BOARD DATA ")
print("-------------------------------------------------------------------------------")

# Inclination feature repetition: default 1
INCLINATION_IMPORTANCE = 1
X_kilter, y_kilter = load_kilter_dataset_sparse(DATA_DIR, inclination_importance=INCLINATION_IMPORTANCE)

print(f"Inclination copies: {INCLINATION_IMPORTANCE}")
print(f"Number of input features: {X_kilter.shape[1]}")

print("\nDataset summary")
print("X shape:", X_kilter.shape)
print("y shape:", y_kilter.shape)

# Inspect the number of samples per grade
grades, counts = np.unique(y_kilter + 3, return_counts=True)

"""
for grade, count in zip(grades, counts):
    print(f"V{grade}: {count} climbing problems")
"""
    
# First split: 70% training, 30% validation + test
X_kilter_train, X_temp, y_kilter_train, y_temp = train_test_split(X_kilter, y_kilter, test_size=0.30, random_state=2026, stratify=y_kilter)
N_FEATURES = X_kilter_train.shape[1]

# Second split: divide the remaining 30% equally into 15% validation and 15% test
X_kilter_val, X_kilter_test, y_kilter_val, y_kilter_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=2026, stratify=y_temp)

print("\nDataset split")
print("Training:", X_kilter_train.shape, y_kilter_train.shape)
print("Validation:", X_kilter_val.shape, y_kilter_val.shape)
print("Test:", X_kilter_test.shape, y_kilter_test.shape)
print()

Y_kilter_train = np.eye(11, dtype=np.float32)[y_kilter_train]
Y_kilter_val = np.eye(11, dtype=np.float32)[y_kilter_val]

print("-------------------------------------------------------------------------------")
print(" OPTION MENU ")
print("-------------------------------------------------------------------------------")
print("0: Compare custom vs. Scikit-learn multinomial logistic regression.")
print("1: Compare Multinominal Logistic Regression vs. two NN architectures.")
print("2: Explore different Learning-rates for two NN architectures.")
print("3: Explore inverse time Learning-rates for two NN architectures.")
print("4: Explore different activation functions for two NN architectures.")
print("5: Explore different batch sizes for two NN architectures.")
print("6: Explore different L2 regularization for two NN architectures.")
print("7: Random Forest maximum-depth investigation.")
print("8: Random Forest number of trees investigation.")
print("9: Final test: best NN vs Random Forest.")
print("-------------------------------------------------------------------------------")
number = float(input("Choose a number: "))
print()

if number == 0:

    # ============================================================
    # PART 0: Custom vs. Scikit-learn multinomial logistic regression
    # ============================================================

    # Custom logistic regression
    print("\nTraining custom logistic regression...")

    architecture = [N_FEATURES, 11]
    layers = create_layers_batch(network_input_size=architecture[0], layer_output_sizes=architecture[1:], seed=2026)

    start_time = perf_counter()

    custom_result = train_neural_network(X_kilter_train, Y_kilter_train, layers, [softmax], [None], eta0=0.001, optimizer="adam", batch_size=128,
                                         n_epochs=40, schedule="constant", seed=2026, X_val=X_kilter_val, y_val=Y_kilter_val, regularization="l2",
                                         lmbda=1e-4, early_stopping_patience=5)

    custom_time = perf_counter() - start_time

    # Calculate predictions using the trained weights
    trained_layers = custom_result["best_layers"]

    _, _, custom_train_prob = feed_forward_saver_batch(X_kilter_train, trained_layers, [softmax])
    _, _, custom_val_prob = feed_forward_saver_batch(X_kilter_val, trained_layers, [softmax])

    print("Epochs completed:", custom_result["epochs"])
    print("Best epoch:", custom_result["best_epoch"])
    print("Best validation CE:", custom_result["best_val_ce"])

    # Scikit-learn logistic regression
    print("\nTraining Scikit-learn logistic regression...")

    sklearn_lr = LogisticRegression(solver="saga", C=1.0, max_iter=1000, tol=1e-3, fit_intercept=True, class_weight=None, random_state=2026)
    start_time = perf_counter()

    sklearn_lr.fit(X_kilter_train, y_kilter_train)

    sklearn_time = perf_counter() - start_time

    assert np.array_equal(sklearn_lr.classes_, np.arange(11))

    sklearn_train_prob = sklearn_lr.predict_proba(X_kilter_train)
    sklearn_val_prob = sklearn_lr.predict_proba(X_kilter_val)
    print("Iterations:", sklearn_lr.n_iter_)

    # Evaluate both implementations
    probabilities = {
        "Custom": (custom_train_prob, custom_val_prob),
        "Scikit-learn": (sklearn_train_prob, sklearn_val_prob)
    }
    training_times = {
        "Custom": custom_time,
        "Scikit-learn": sklearn_time
    }

    comparison_results = {}

    for model_name, (train_prob, val_prob) in probabilities.items():

        train_predictions = np.argmax(train_prob, axis=1)
        val_predictions = np.argmax(val_prob, axis=1)

        comparison_results[model_name] = {
            "train_ce": log_loss(
                y_kilter_train, train_prob, labels=np.arange(11)
            ),
            "val_ce": log_loss(
                y_kilter_val, val_prob, labels=np.arange(11)
            ),
            "train_acc": accuracy_score(
                y_kilter_train, train_predictions
            ),
            "val_acc": accuracy_score(
                y_kilter_val, val_predictions
            ),
            "time": training_times[model_name]
        }

    # Print comparison
    print("\nLOGISTIC REGRESSION COMPARISON")

    print(
        f"{'Model':<15} "
        f"{'Train CE':>12} "
        f"{'Val CE':>12} "
        f"{'Train Acc':>12} "
        f"{'Val Acc':>12} "
        f"{'Time (s)':>12}"
    )

    print("-" * 80)

    for model_name, result in comparison_results.items():

        print(
            f"{model_name:<15} "
            f"{result['train_ce']:>12.5f} "
            f"{result['val_ce']:>12.5f} "
            f"{100 * result['train_acc']:>11.2f}% "
            f"{100 * result['val_acc']:>11.2f}% "
            f"{result['time']:>12.2f}"
        )

    # Compare predictions on the validation set
    custom_pred = np.argmax(custom_val_prob, axis=1)
    sklearn_pred = np.argmax(sklearn_val_prob, axis=1)

    agreement = np.mean(custom_pred == sklearn_pred)

    print(f"\nValidation prediction agreement: {agreement * 100:.2f}%")
    print(f"Scikit-learn iterations: {sklearn_lr.n_iter_[0]}")

if number == 1:

    # ============================================================
    # PART 1: Apply Multinomial logistic-regression baseline and NNs
    # ============================================================

    architectures = {
        "Logistic reg.": [N_FEATURES, 11],
        "NN 1x100": [N_FEATURES, 100, 11],
        "NN 2x100": [N_FEATURES, 100, 100, 11],
    }

    results = {}
    for network_name, architecture in architectures.items():

        print(f"CALCULATING {network_name}")
        n_hidden = len(architecture) - 2
        # He initialization for ReLU hidden layers
        layers = create_layers_batch(network_input_size=architecture[0], layer_output_sizes=architecture[1:], seed=2026, hidden_activation="relu")
        # ReLU hidden layers and softmax output
        activations = [relu] * n_hidden + [softmax]
        # No separate softmax derivative is needed
        activation_ders = [relu_derivative] * n_hidden + [None]

        # Train the network
        result = train_neural_network(X_kilter_train, Y_kilter_train, layers, activations, activation_ders, eta0=0.001,
                                    optimizer="adam", batch_size=128, n_epochs=40, schedule="constant", seed=2026,
                                    X_val=X_kilter_val, y_val=Y_kilter_val, regularization="l2", lmbda=1e-4, early_stopping_patience=5)
        results[network_name] = result

    # print the results in the terminal
    for network_name, architecture in architectures.items():
        result = results[network_name]
        metrics = get_best_metrics(result)
        print(f"\n{network_name}")
        print(f"Architecture: {architecture}")
        print(f"Epochs completed: {result['epochs']}")
        print(f"Best validation epoch: {metrics['epoch']}")
        print(f"Training cross-entropy: {metrics['train_ce']:.6f}")
        print(f"Validation cross-entropy: {metrics['val_ce']:.6f}")
        print(f"Training accuracy: {100 * metrics['train_acc']:.2f}%")
        print(f"Validation accuracy: {100 * metrics['val_acc']:.2f}%")

    plt_learning_curves(results, RESULTS_DIR_1, start_epoch=1)

    print("\n VALIDATION DIAGNOSTICS")

    for model_name, result in results.items():
        best_ce_epoch = np.argmin(result["val_cost_history"])
        best_acc_epoch = np.argmax(result["val_accuracy_history"])
        print(
            f"{model_name}: "
            f"Best CE epoch={best_ce_epoch}, "
            f"Best accuracy epoch={best_acc_epoch}"
        )

    print("-------------------------------------------------------------------------------")
    print(" Find the results in P3/results/part_1 ")
    print("-------------------------------------------------------------------------------")

if number == 2:

    # ============================================================
    # PART 2: Learning-rate investigation for NNs
    # ============================================================

    architectures = {
        "NN 1x100": [N_FEATURES, 100, 11],
        "NN 2x100": [N_FEATURES, 100, 100, 11]
    }
        
    learning_rates = [3e-4, 1e-3, 3e-3]
    learning_rate_results = {}

    for network_name, architecture in architectures.items():

        print(f"CALCULATING {network_name}")
        learning_rate_results[network_name] = {}
        n_hidden = len(architecture) - 2
        activations = [relu] * n_hidden + [softmax]
        activation_ders = [relu_derivative] * n_hidden + [None]

        for eta in learning_rates:
            print(f"Learning rate: {eta}")
            # Same initialization for a controlled comparison
            layers = create_layers_batch(architecture[0], architecture[1:], seed=2026, hidden_activation="relu")
            result = train_neural_network(X_kilter_train, Y_kilter_train, layers, activations, activation_ders, eta0=eta,
                                    optimizer="adam", batch_size=128, n_epochs=40, schedule="constant", seed=2026,
                                    X_val=X_kilter_val, y_val=Y_kilter_val, regularization="l2", lmbda=1e-4, early_stopping_patience=5)
            learning_rate_results[network_name][eta] = result

    # Print all six configurations
    print("\nLEARNING-RATE COMPARISON")
    print(
        f"{'Network':<8} {'Eta':>10} "
        f"{'Train CE':>12} {'Val CE':>12} "
        f"{'Train Acc':>12} {'Val Acc':>12}"
        f"{'Best epoch':>12}"
    )
    print("-" * 80)

    for network_name, rate_results in learning_rate_results.items():
        for eta, result in sorted(rate_results.items()):
            metrics = get_best_metrics(result)
            print(
                f"{network_name:<8} "
                f"{eta:>10.4g} "
                f"{metrics['train_ce']:>12.5f} "
                f"{metrics['val_ce']:>12.5f} "
                f"{100 * metrics['train_acc']:>11.2f}% "
                f"{100 * metrics['val_acc']:>11.2f}%"
                f"{metrics['epoch']:>11.2f}"
            )

    for network_name, rate_results in learning_rate_results.items():
        best_eta, best_result = min(rate_results.items(), key=selection_key)
        best_metrics = get_best_metrics(best_result)
        print(
            f"\n{network_name} - Best learning rate: {best_eta:g}"
            f"\nBest validation epoch: {best_metrics['epoch']}"
            f"\nValidation accuracy: "
            f"{100 * best_metrics['val_acc']:.2f}%"
            f"\nValidation cross-entropy: "
            f"{best_metrics['val_ce']:.6f}"
        )

if number == 3:

    # ============================================================
    # PART 3: Inverse time Learning-rate investigation for NNs: Changing the decay scale
    # ============================================================

    architectures = {
        "NN 1x100": [N_FEATURES, 100, 11],
        "NN 2x100": [N_FEATURES, 100, 100, 11]
    }
        
    decay_scales = [10.0, 5.0, 1.0]
    decay_scale_results = {}

    for network_name, architecture in architectures.items():

        print(f"CALCULATING {network_name}")
        decay_scale_results[network_name] = {}
        n_hidden = len(architecture) - 2
        activations = [relu] * n_hidden + [softmax]
        activation_ders = [relu_derivative] * n_hidden + [None]

        for eta in decay_scales:
            print(f"Decay scale: {eta}")
            # Same initialization for a controlled comparison
            layers = create_layers_batch(architecture[0], architecture[1:], seed=2026, hidden_activation="relu")

            if network_name == "NN 1x100":
                result = train_neural_network(X_kilter_train, Y_kilter_train, layers, activations, activation_ders, eta0=0.003,
                                    optimizer="adam", batch_size=128, n_epochs=40, schedule="inverse_time", decay_scale=eta, seed=2026,
                                    X_val=X_kilter_val, y_val=Y_kilter_val, regularization="l2", lmbda=1e-4, early_stopping_patience=5)
            if network_name == "NN 2x100":
                result = train_neural_network(X_kilter_train, Y_kilter_train, layers, activations, activation_ders, eta0=0.003,
                                    optimizer="adam", batch_size=128, n_epochs=40, schedule="inverse_time", decay_scale=eta, seed=2026,
                                    X_val=X_kilter_val, y_val=Y_kilter_val, regularization="l2", lmbda=1e-4, early_stopping_patience=5)
                
            decay_scale_results[network_name][eta] = result

    # Print all six configurations
    print("\nInverse time Learning-rate: DECAY SCALE COMPARISON")
    print(
        f"{'Network':<8} {'Decay scale':>10} "
        f"{'Train CE':>12} {'Val CE':>12} "
        f"{'Train Acc':>12} {'Val Acc':>12}"
        f"{'Best epoch':>12}"
    )
    print("-" * 80)
  
    for network_name, rate_results in decay_scale_results.items():
        for eta, result in sorted(rate_results.items()):
            metrics = get_best_metrics(result)
            print(
                f"{network_name:<8} "
                f"{eta:>10.4g} "
                f"{metrics['train_ce']:>12.5f} "
                f"{metrics['val_ce']:>12.5f} "
                f"{100 * metrics['train_acc']:>11.2f}% "
                f"{100 * metrics['val_acc']:>11.2f}%"
                f"{metrics['epoch']:>11.2f}"
            )

    for network_name, rate_results in decay_scale_results.items():
        best_eta, best_result = min(rate_results.items(), key=selection_key)
        best_metrics = get_best_metrics(best_result)
        print(
            f"\n{network_name} - Best decay scale: {best_eta:g}"
            f"\nBest validation epoch: {best_metrics['epoch']}"
            f"\nValidation accuracy: "
            f"{100 * best_metrics['val_acc']:.2f}%"
            f"\nValidation cross-entropy: "
            f"{best_metrics['val_ce']:.6f}"
        )

if number == 4:
            
# ============================================================
# PART 4: Activation functions
# ============================================================

    architectures = {
        "NN 1x100": [N_FEATURES, 100, 11],
        "NN 2x100": [N_FEATURES, 100, 100, 11]
    }

    activation_options = {
        "sigmoid": (sigmoid, sigmoid_derivative),
        "relu": (relu, relu_derivative),
        "leaky_relu": (leaky_relu, leaky_relu_derivative)
    }

    activation_arch_results = {}

    for arch_name, architecture in architectures.items():
        print(f"CALCULATING {arch_name}")
        activation_arch_results[arch_name] = {}
        n_hidden = len(architecture) - 2

        for activation_name, (activation, derivative) in activation_options.items():

            # Initialize for the chosen hidden activation
            print(f"Activation function: {activation_name}")
            activations = [activation] * n_hidden + [softmax]
            activation_ders = [derivative] * n_hidden + [None]
            layers = create_layers_batch(network_input_size=architecture[0], layer_output_sizes=architecture[1:], seed=2026, hidden_activation=activation_name)

            # Select the best learning rate from the previous part: 0.001 for 1x100 and 0.0003 for 2x100
            if arch_name == "NN 1x100":
                result = train_neural_network(X_kilter_train, Y_kilter_train, layers, activations, activation_ders, eta0=0.003,
                                    optimizer="adam", batch_size=128, n_epochs=40, schedule="constant", seed=2026,
                                    X_val=X_kilter_val, y_val=Y_kilter_val, regularization="l2", lmbda=1e-4, early_stopping_patience=5)
            if arch_name == "NN 2x100":
                result = train_neural_network(X_kilter_train, Y_kilter_train, layers, activations, activation_ders, eta0=0.003,
                                    optimizer="adam", batch_size=128, n_epochs=40, schedule="constant", seed=2026,
                                    X_val=X_kilter_val, y_val=Y_kilter_val, regularization="l2", lmbda=1e-4, early_stopping_patience=5)
            activation_arch_results[arch_name][activation_name] = result

    # Print results
    print("\n ACTIVATION FUNCTION / ARCHITECTURE COMPARISON")
    print(
        f"{'Architecture':<13} {'Activation':<12} "
        f"{'Train CE':>10} {'Val CE':>10} "
        f"{'Train Acc':>11} {'Val Acc':>11} "
        f"{'Best CE epoch':>14}"
    )
    print("-" * 89)

    for arch_name, activation_results in activation_arch_results.items():

        for activation_name, result in activation_results.items():
            metrics = get_best_metrics(result)
            train_ce = metrics["train_ce"]
            val_ce = metrics["val_ce"]
            train_acc = metrics["train_acc"]
            val_acc = metrics["val_acc"]
            best_ce_epoch = metrics["epoch"]
            print(
                f"{arch_name:<13} "
                f"{activation_name:<12} "
                f"{train_ce:>10.5f} "
                f"{val_ce:>10.5f} "
                f"{100 * train_acc:>10.2f}% "
                f"{100 * val_acc:>10.2f}% "
                f"{best_ce_epoch:>14d}"
            )

    # Select best configurations
    best_configs_e_b = {}
    print("\nBEST ACTIVATION FOR EACH ARCHITECTURE")

    for arch_name, activation_results in activation_arch_results.items():

        best_activation, best_result = min(
            activation_results.items(),
            key=selection_key
        )
        best_metrics = get_best_metrics(best_result)
        print(
            f"\n{arch_name} - Best activation function: {best_activation}"
            f"\nBest validation epoch: {best_metrics['epoch']}"
            f"\nValidation accuracy: "
            f"{100 * best_metrics['val_acc']:.2f}%"
            f"\nValidation cross-entropy: "
            f"{best_metrics['val_ce']:.6f}"
        )

    plt_activation_architecture_heatmaps(activation_arch_results, RESULTS_DIR_4)

    print("-------------------------------------------------------------------------------")
    print(" Find the results in P3/results/part_4 ")
    print("-------------------------------------------------------------------------------")

if number == 5:

    # ============================================================
    # PART 5: Change the batch size
    # ============================================================

    architectures = {
        "NN 1x100": [N_FEATURES, 100, 11],
        "NN 2x100": [N_FEATURES, 100, 100, 11]
    }
        
    batch_sizes = [120, 500, 800]
    batch_size_results = {}

    for network_name, architecture in architectures.items():

        print(f"CALCULATING {network_name}")
        batch_size_results[network_name] = {}
        n_hidden = len(architecture) - 2
        activations_1 = [relu] * n_hidden + [softmax]
        activation_ders_1 = [relu_derivative] * n_hidden + [None]
        activations_2 = [relu] * n_hidden + [softmax]
        activation_ders_2 = [relu_derivative] * n_hidden + [None]

        for size in batch_sizes:
            print(f"Batch size: {size}")
            # Same initialization for a controlled comparison
            layers = create_layers_batch(architecture[0], architecture[1:], seed=2026, hidden_activation="relu")

            if network_name == "NN 1x100":
                result = train_neural_network(X_kilter_train, Y_kilter_train, layers, activations_1, activation_ders_1, eta0=0.003,
                                    optimizer="adam", batch_size=size, n_epochs=40, schedule="constant", seed=2026,
                                    X_val=X_kilter_val, y_val=Y_kilter_val, regularization="l2", lmbda=1e-4, early_stopping_patience=5)
            if network_name == "NN 2x100":
                result = train_neural_network(X_kilter_train, Y_kilter_train, layers, activations_2, activation_ders_2, eta0=0.003,
                                    optimizer="adam", batch_size=size, n_epochs=40, schedule="constant", seed=2026,
                                    X_val=X_kilter_val, y_val=Y_kilter_val, regularization="l2", lmbda=1e-4, early_stopping_patience=5)
                
            batch_size_results[network_name][size] = result

    # Print all six configurations
    print("\nBATCH SIZE COMPARISON")
    print(
        f"{'Network':<8} {'Batch size':>10} "
        f"{'Train CE':>12} {'Val CE':>12} "
        f"{'Train Acc':>12} {'Val Acc':>12}"
        f"{'Best epoch':>12}"
    )
    print("-" * 80)

    for network_name, rate_results in batch_size_results.items():
        for eta, result in sorted(rate_results.items()):
            metrics = get_best_metrics(result)
            print(
                f"{network_name:<8} "
                f"{eta:>10.4g} "
                f"{metrics['train_ce']:>12.5f} "
                f"{metrics['val_ce']:>12.5f} "
                f"{100 * metrics['train_acc']:>11.2f}% "
                f"{100 * metrics['val_acc']:>11.2f}%"
                f"{metrics['epoch']:>11.2f}"
            )

    for network_name, rate_results in batch_size_results.items():
        best_eta, best_result = min(rate_results.items(), key=selection_key)
        best_metrics = get_best_metrics(best_result)
        print(
            f"\n{network_name} - Best batch size: {best_eta:g}"
            f"\nBest validation epoch: {best_metrics['epoch']}"
            f"\nValidation accuracy: "
            f"{100 * best_metrics['val_acc']:.2f}%"
            f"\nValidation cross-entropy: "
            f"{best_metrics['val_ce']:.6f}"
        )

if number == 6:

    # ============================================================
    # PART 6: Change L2 regularization
    # ============================================================

    architectures = {
        "NN 1x100": [N_FEATURES, 100, 11],
        "NN 2x100": [N_FEATURES, 100, 100, 11]
    }
        
    L2_regs = [1e-5, 1e-4, 1e-3, 1e-2]
    L2_reg_results = {}

    for network_name, architecture in architectures.items():

        print(f"CALCULATING {network_name}")
        L2_reg_results[network_name] = {}
        n_hidden = len(architecture) - 2
        activations_1 = [relu] * n_hidden + [softmax]
        activation_ders_1 = [relu_derivative] * n_hidden + [None]
        activations_2 = [relu] * n_hidden + [softmax]
        activation_ders_2 = [relu_derivative] * n_hidden + [None]

        for reg in L2_regs:
            print(f"L2 regularization: {reg}")
            # Same initialization for a controlled comparison
            layers = create_layers_batch(architecture[0], architecture[1:], seed=2026, hidden_activation="relu")

            if network_name == "NN 1x100":
                result = train_neural_network(X_kilter_train, Y_kilter_train, layers, activations_1, activation_ders_1, eta0=0.003,
                                    optimizer="adam", batch_size=500, n_epochs=40, schedule="constant", seed=2026,
                                    X_val=X_kilter_val, y_val=Y_kilter_val, regularization="l2", lmbda=reg, early_stopping_patience=5)
            if network_name == "NN 2x100":
                result = train_neural_network(X_kilter_train, Y_kilter_train, layers, activations_2, activation_ders_2, eta0=0.003,
                                    optimizer="adam", batch_size=500, n_epochs=40, schedule="constant", seed=2026,
                                    X_val=X_kilter_val, y_val=Y_kilter_val, regularization="l2", lmbda=reg, early_stopping_patience=5)
                
            L2_reg_results[network_name][reg] = result

    # Print all six configurations
    print("\nREGULARIZATION COMPARISON")
    print(
        f"{'Network':<8} {'L2 reg.':>10} "
        f"{'Train CE':>12} {'Val CE':>12} "
        f"{'Train Acc':>12} {'Val Acc':>12}"
        f"{'Best epoch':>12}"
    )
    print("-" * 80)

    for network_name, rate_results in L2_reg_results.items():
        for eta, result in sorted(rate_results.items()):
            metrics = get_best_metrics(result)
            print(
                f"{network_name:<8} "
                f"{eta:>10.4g} "
                f"{metrics['train_ce']:>12.5f} "
                f"{metrics['val_ce']:>12.5f} "
                f"{100 * metrics['train_acc']:>11.2f}% "
                f"{100 * metrics['val_acc']:>11.2f}%"
                f"{metrics['epoch']:>11.2f}"
            )

    for network_name, rate_results in L2_reg_results.items():
        best_eta, best_result = min(rate_results.items(), key=selection_key)
        best_metrics = get_best_metrics(best_result)
        print(
            f"\n{network_name} - Best L2 reg.: {best_eta:g}"
            f"\nBest validation epoch: {best_metrics['epoch']}"
            f"\nValidation accuracy: "
            f"{100 * best_metrics['val_acc']:.2f}%"
            f"\nValidation cross-entropy: "
            f"{best_metrics['val_ce']:.6f}"
        )

if number == 7:

    # ============================================================
    # PART 7: Random Forest maximum-depth investigation
    # ============================================================

    depths = [10, 20, 30, 40, 50 ,60, 70, 80, 90, 100]
    rf_results = []

    print("\nRANDOM FOREST: MAXIMUM DEPTH INVESTIGATION")

    for depth in depths:
        print(f"Training Random Forest with max_depth={depth}")

        rf = RandomForestClassifier(n_estimators=30, criterion="gini", max_features="sqrt",
                                    max_depth=depth, min_samples_leaf=5, bootstrap=True,
                                    n_jobs=2, random_state=2026)

        start_time = perf_counter()
        rf.fit(X_kilter_train, y_kilter_train)
        training_time = perf_counter() - start_time

        # Training predictions
        train_pred = rf.predict(X_kilter_train)
        train_prob = rf.predict_proba(X_kilter_train)

        # Validation predictions
        val_pred = rf.predict(X_kilter_val)
        val_prob = rf.predict_proba(X_kilter_val)

        rf_results.append({
            "depth": depth,
            "train_acc": accuracy_score(
                y_kilter_train, train_pred
            ),
            "val_acc": accuracy_score(
                y_kilter_val, val_pred
            ),
            "train_ce": log_loss(
                y_kilter_train, train_prob,
                labels=np.arange(11)
            ),
            "val_ce": log_loss(
                y_kilter_val, val_prob,
                labels=np.arange(11)
            ),
            "time": training_time
        })

    # Print comparison table
    print("\nMAXIMUM DEPTH COMPARISON")
    print(
        f"{'Depth':>8} "
        f"{'Train CE':>12} {'Val CE':>12} "
        f"{'Train Acc':>12} {'Val Acc':>12} "
        f"{'Time (s)':>10}"
    )
    print("-" * 75)

    for result in rf_results:
        print(
            f"{result['depth']:>8d} "
            f"{result['train_ce']:>12.5f} "
            f"{result['val_ce']:>12.5f} "
            f"{100 * result['train_acc']:>11.2f}% "
            f"{100 * result['val_acc']:>11.2f}% "
            f"{result['time']:>10.2f}"
        )

    # Select by validation accuracy, CE as tie-breaker
    best_result = min(
        rf_results,
        key=lambda r: (-r["val_acc"], r["val_ce"])
    )

    print(
        f"\nBest max_depth: {best_result['depth']}"
        f"\nValidation accuracy: "
        f"{100 * best_result['val_acc']:.2f}%"
        f"\nValidation CE: {best_result['val_ce']:.5f}"
    )

if number == 8:

    # ============================================================
    # PART 8: Random Forest number of trees investigation
    # ============================================================

    trees = [30, 40, 50 ,60, 70, 80, 90, 100]
    rf_results = []

    print("\nRANDOM FOREST: NUMBER OF TREES INVESTIGATION")

    for tree in trees:
        print(f"Training Random Forest with n_estimators={tree}")

        rf = RandomForestClassifier(n_estimators=tree, criterion="gini", max_features="sqrt",
                                    max_depth=90, min_samples_leaf=5, bootstrap=True,
                                    n_jobs=2, random_state=2026)

        start_time = perf_counter()
        rf.fit(X_kilter_train, y_kilter_train)
        training_time = perf_counter() - start_time

        # Training predictions
        train_pred = rf.predict(X_kilter_train)
        train_prob = rf.predict_proba(X_kilter_train)

        # Validation predictions
        val_pred = rf.predict(X_kilter_val)
        val_prob = rf.predict_proba(X_kilter_val)

        rf_results.append({
            "tree": tree,
            "train_acc": accuracy_score(
                y_kilter_train, train_pred
            ),
            "val_acc": accuracy_score(
                y_kilter_val, val_pred
            ),
            "train_ce": log_loss(
                y_kilter_train, train_prob,
                labels=np.arange(11)
            ),
            "val_ce": log_loss(
                y_kilter_val, val_prob,
                labels=np.arange(11)
            ),
            "time": training_time
        })

    # Print comparison table
    print("\nNUMBER OF TREES COMPARISON")
    print(
        f"{'Tree':>8} "
        f"{'Train CE':>12} {'Val CE':>12} "
        f"{'Train Acc':>12} {'Val Acc':>12} "
        f"{'Time (s)':>10}"
    )
    print("-" * 75)

    for result in rf_results:
        print(
            f"{result['tree']:>8d} "
            f"{result['train_ce']:>12.5f} "
            f"{result['val_ce']:>12.5f} "
            f"{100 * result['train_acc']:>11.2f}% "
            f"{100 * result['val_acc']:>11.2f}% "
            f"{result['time']:>10.2f}"
        )

    # Select by validation accuracy, CE as tie-breaker
    best_result = min(
        rf_results,
        key=lambda r: (-r["val_acc"], r["val_ce"])
    )

    print(
        f"\nBest number of trees: {best_result['tree']}"
        f"\nValidation accuracy: "
        f"{100 * best_result['val_acc']:.2f}%"
        f"\nValidation CE: {best_result['val_ce']:.5f}"
    )

if number == 9:

    # ============================================================
    # PART 9: Final test - Best NN vs. Random Forest
    # ============================================================

    labels = np.arange(11)
    grade_names = [f"V{grade}" for grade in range(3, 14)]

    # BEST NEURAL NETWORK

    architecture = [N_FEATURES, 100, 100, 11]
    activation_funcs = [leaky_relu, leaky_relu, softmax]
    activation_ders = [leaky_relu_derivative,leaky_relu_derivative, None]

    layers = create_layers_batch(network_input_size=architecture[0], layer_output_sizes=architecture[1:],
                                 seed=2026, hidden_activation="leaky_relu")

    print("\nTRAINING FINAL NN CONFIGURATION")

    start_time = perf_counter()
    nn_result = train_neural_network(X_kilter_train, Y_kilter_train, layers, activation_funcs, activation_ders,
                                     eta0=0.003, optimizer="adam", batch_size=128, n_epochs=40, schedule="constant",
                                     seed=2026, X_val=X_kilter_val, y_val=Y_kilter_val, regularization="l2",
                                     lmbda=1e-4, early_stopping_patience=5)

    nn_training_time = perf_counter() - start_time

    # Restore the checkpoint with minimum validation CE
    nn_layers = nn_result["best_layers"]
    if nn_layers is None:
        raise RuntimeError("No best NN checkpoint was saved.")

    # NN validation predictions
    _, _, nn_val_prob = feed_forward_saver_batch(X_kilter_val, nn_layers, activation_funcs)

    # NN test predictions
    _, _, nn_test_prob = feed_forward_saver_batch(X_kilter_test, nn_layers, activation_funcs)

    nn_val_pred = np.argmax(nn_val_prob, axis=1)
    nn_test_pred = np.argmax(nn_test_prob, axis=1)

    # BEST RANDOM FOREST

    print("\nTRAINING FINAL RANDOM FOREST CONFIGURATION")

    rf = RandomForestClassifier(n_estimators=30, criterion="gini", max_features="sqrt", max_depth=100, min_samples_leaf=5,
                                bootstrap=True, n_jobs=2, random_state=2026)

    start_time = perf_counter()
    rf.fit(X_kilter_train, y_kilter_train)
    rf_training_time = perf_counter() - start_time
    assert np.array_equal(rf.classes_, labels)

    # Random Forest predictions
    rf_val_prob = rf.predict_proba(X_kilter_val)
    rf_test_prob = rf.predict_proba(X_kilter_test)

    rf_val_pred = rf.predict(X_kilter_val)
    rf_test_pred = rf.predict(X_kilter_test)

    # FINAL PERFORMANCE COMPARISON

    models = {
        "NN 2x100 (Leaky ReLU)": {
            "val_prob": nn_val_prob,
            "val_pred": nn_val_pred,
            "test_prob": nn_test_prob,
            "test_pred": nn_test_pred,
            "time": nn_training_time,
            "file_prefix": "NN_2x100"
        },
        "Random Forest": {
            "val_prob": rf_val_prob,
            "val_pred": rf_val_pred,
            "test_prob": rf_test_prob,
            "test_pred": rf_test_pred,
            "time": rf_training_time,
            "file_prefix": "Random_Forest"
        }
    }

    print(
        f"\nNN completed {nn_result['epochs']} epochs; "
        f"best CE epoch: {nn_result['best_epoch']}"
    )

    print("\nFINAL MODEL COMPARISON")

    for name, metrics in models.items():
        val_acc = accuracy_score(y_kilter_val, metrics["val_pred"])
        val_ce = log_loss(y_kilter_val, metrics["val_prob"], labels=labels)
        test_acc = accuracy_score(y_kilter_test, metrics["test_pred"])
        test_ce = log_loss(y_kilter_test, metrics["test_prob"], labels=labels)
        test_macro_f1 = f1_score(y_kilter_test, metrics["test_pred"], labels=labels, average="macro", zero_division=0)

        print()
        print(
            f"{'Model':<25} {'Val acc':>9} {'Val CE':>10} "
            f"{'Test acc':>10} {'Test CE':>10} "
            f"{'Macro F1':>10} {'Fit (s)':>10}"
        )
        print("-" * 92)

        print(
            f"{name:<25} "
            f"{100 * val_acc:>8.2f}% "
            f"{val_ce:>10.5f} "
            f"{100 * test_acc:>9.2f}% "
            f"{test_ce:>10.5f} "
            f"{test_macro_f1:>10.4f} "
            f"{metrics['time']:>10.2f}"
        )

        # Detailed classification report
        print(f"\n{name}: CLASSIFICATION REPORT (TEST SET)")

        print(classification_report(
            y_kilter_test,
            metrics["test_pred"],
            labels=labels,
            target_names=grade_names,
            digits=3,
            zero_division=0
        ))

        # Confusion matrix
        cm = confusion_matrix(y_kilter_test, metrics["test_pred"], labels=labels)
        print(f"\n{name}: CONFUSION MATRIX (COUNTS)")
        print(cm)

        # Save normalized confusion matrix plots
        plt_confusion_matrix(
            cm,
            plots_dir=RESULTS_DIR_9,
            filename=f"{metrics['file_prefix']}_confusion_matrix",
            title=f"{name}: test-set confusion matrix"
        )

    print(f"\nResults saved to: {RESULTS_DIR_9}")



    






