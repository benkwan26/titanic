import numpy as np
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
from sklearn.metrics import accuracy_score

def ada_random(X_train, X_test, y_train, y_test):
    clf = AdaBoostClassifier(random_state=0)
    score = clf.fit(X_train, y_train).score(X_test, y_test)
    print(f"Initial Accuracy: {score:.2%}\n")
    
    params = {'n_estimators': [50, 100, 200, 300, 400, 500, 800, 1000],
              'learning_rate': [1.0, 0.1, 0.01, 0.001]}

    rand_search = RandomizedSearchCV(AdaBoostClassifier(random_state=0), params, scoring='accuracy', random_state=0, cv=5)
    rand_search.fit(X_train, y_train)
    rand_params = rand_search.best_params_

    print(f"Random Train Accuracy: {rand_search.best_score_:.2%}")
    preds = rand_search.predict(X_test)
    print(f"Random Test Accuracy: {accuracy_score(preds, y_test):.2%}\n")

    return rand_params

def ada_grid(rand_params, X_train, X_test, y_train, y_test):
    n_estimators = np.linspace(rand_params['n_estimators'] - 50, rand_params['n_estimators'] + 50, 3).astype(int)
    learning_rate = np.linspace(rand_params['learning_rate'] * 0.9, rand_params['learning_rate'] * 1.1, 3)

    params = {'n_estimators': n_estimators,
              'learning_rate': learning_rate}

    grid_search = GridSearchCV(AdaBoostClassifier(random_state=0), params, scoring='accuracy', cv=5)
    grid_search.fit(X_train, y_train)
    grid_params = grid_search.best_params_

    print(f"Grid Train Accuracy: {grid_search.best_score_:.2%}")
    preds = grid_search.predict(X_test)
    print(f"Grid Test Accuracy: {accuracy_score(preds, y_test):.2%}\n")
    
    return grid_params