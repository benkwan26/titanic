import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
from sklearn.metrics import accuracy_score

def rf_random(X_train, X_test, y_train, y_test):
    clf = RandomForestClassifier(random_state=0)
    score = clf.fit(X_train, y_train).score(X_test, y_test)
    print(f"Initial Accuracy: {score:.2%}\n")

    params = {'criterion': ['gini', 'entropy'],
              'n_estimators': [20, 50, 100, 200, 300, 400, 500, 800, 1000],
              'max_depth': np.arange(3, 50),
              'min_samples_split': np.arange(1, 1000),
              'max_features': ['sqrt', 'log2'],
              'max_samples': np.linspace(0.1, 0.9, 10)}

    rand_search = RandomizedSearchCV(RandomForestClassifier(random_state=0), params, scoring='accuracy', random_state=0, cv=5)
    rand_search.fit(X_train, y_train)
    rand_params = rand_search.best_params_

    print(f"Random Train Accuracy: {rand_search.best_score_:.2%}")
    preds = rand_search.predict(X_test)
    print(f"Random Test Accuracy: {accuracy_score(preds, y_test):.2%}\n")

    return rand_params

def rf_grid(rand_params, X_train, X_test, y_train, y_test):
    n_estimators = np.linspace(rand_params['n_estimators'] - 10, rand_params['n_estimators'] + 10, 3).astype(int)
    min_samples_split = np.arange(rand_params['min_samples_split'] - 3, rand_params['min_samples_split'] + 3).astype(int)
    max_samples = np.linspace(rand_params['max_samples'] - .05, rand_params['max_samples'] + .05, 6)
    max_depth = np.arange(rand_params['max_depth'] - 5, rand_params['max_depth'] + 5).astype(int)

    params = {'criterion': [rand_params['criterion']],
              'n_estimators': n_estimators,
              'max_depth': max_depth,
              'min_samples_split': min_samples_split,
              'max_features': [rand_params['max_features']],
              'max_samples': max_samples}

    grid_search = GridSearchCV(RandomForestClassifier(random_state=0), params, scoring='accuracy', cv=5)
    grid_search.fit(X_train, y_train)
    grid_params = grid_search.best_params_

    print(f"Grid Train Accuracy: {grid_search.best_score_:.2%}")
    preds = grid_search.predict(X_test)
    print(f"Grid Test Accuracy: {accuracy_score(preds, y_test):.2%}\n")

    return grid_params