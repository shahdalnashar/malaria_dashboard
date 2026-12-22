"""
Malaria Detection Project
Extra Classification Models:
1. Decision Tree
2. Gaussian Naive Bayes

This file works independently from the other project files.
"""

# ==============================
# 1. IMPORT LIBRARIES
# ==============================

from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score


# ==============================
# 2. TRAIN DECISION TREE
# ==============================

def train_decision_tree(X_train, y_train):
    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=10,
        random_state=42
    )

    model.fit(X_train, y_train)
    return model


# ==============================
# 3. TRAIN NAIVE BAYES
# ==============================

def train_naive_bayes(X_train, y_train):
    model = GaussianNB()
    model.fit(X_train, y_train)
    return model


# ==============================
# 4. TRAIN ALL EXTRA MODELS
# ==============================

def train_extra_models(X_train, y_train):
    models = {}

    models["Decision Tree"] = train_decision_tree(X_train, y_train)
    models["Naive Bayes"] = train_naive_bayes(X_train, y_train)

    return models


# ==============================
# 5. MAKE PREDICTIONS
# ==============================

def predict_extra_models(models, X_test):
    predictions = {}

    for model_name, model in models.items():
        predictions[model_name] = model.predict(X_test)

    return predictions


# ==============================
# 6. PREDICT PROBABILITIES
# ==============================

def predict_probabilities(models, X_test):
    probabilities = {}

    for model_name, model in models.items():
        probabilities[model_name] = model.predict_proba(X_test)

    return probabilities


# ==============================
# 7. INDEPENDENT TESTING
# ==============================

if __name__ == "__main__":
    print("Malaria Detection - Extra Models Testing")

    # Generate a temporary dataset for testing only
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        n_classes=2,
        random_state=42
    )

    # Split the temporary dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Train models
    models = train_extra_models(X_train, y_train)

    # Make predictions
    predictions = predict_extra_models(models, X_test)

    # Display accuracy for independent testing
    for model_name, y_pred in predictions.items():
        accuracy = accuracy_score(y_test, y_pred)

        print("\nModel:", model_name)
        print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nAll models tested successfully!")
