import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

from preprocessing import insert_missing_vals, bin_ages, bin_names, bin_tickets
from random_forest import rf_random, rf_grid
from adaboost import ada_random, ada_grid

def main():
    # ----- LOAD DATA -----
    train_df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')

    survived = train_df['Survived']
    train_df.drop(['Survived'], axis=1, inplace=True)

    train_idx = train_df['PassengerId']

    combined_df = pd.concat([train_df, test_df]).reset_index(drop=True)

    # ----- PREPROCESS -----
    combined_df = insert_missing_vals(combined_df)
    combined_df = bin_names(combined_df)
    combined_df = bin_ages(combined_df)
    combined_df = bin_tickets(combined_df)

    combined_df.drop(['Name', 'Age', 'Ticket', 'Fare', 'Ticket_Count', 'Fare_Per_Ticket'], axis=1, inplace=True) # Drop old columns

    # Encode
    combined_df.set_index('PassengerId', inplace=True)
    label_enc = combined_df.copy()
    label_enc = label_enc.astype(str)
    label_enc = label_enc.apply(LabelEncoder().fit_transform)

    one_hot = label_enc.copy()
    one_hot = pd.get_dummies(one_hot, columns=['Sex', 'Embarked', 'Title'])

    # ----- ANALYSIS -----
    X = one_hot.loc[train_idx].values
    y = survived.values

    scaler = MinMaxScaler()
    scaler.fit(X)
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=.2, random_state=0)

    print("RANDOM FOREST:")
    params = rf_random(X_train, X_test, y_train, y_test)
    params = rf_grid(params, X_train, X_test, y_train, y_test)

    print("ADABOOST:")
    params = ada_random(X_train, X_test, y_train, y_test)
    params = ada_grid(params, X_train, X_test, y_train, y_test)
    
    return

if __name__ == '__main__':
    main()