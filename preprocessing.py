import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def insert_missing_vals(df):
    y = df['Age'].value_counts()
    x = y.index.values

    plt.bar(x, y)
    plt.title('All Ages')
    plt.xlabel("Age")
    plt.ylabel("Count")
    plt.show()

    class_age = df[['Pclass', 'Age']]

    for i in range(1, 4):
        y = class_age[class_age['Pclass'] == i]['Age'].value_counts()
        x = y.index.values

        plt.bar(x, y)
        plt.title('Class ' + str(i))
        plt.xlabel("Age")
        plt.ylabel("Count")
        plt.show()

    medians = class_age.groupby('Pclass').median()
    # print(medians)

    # For each missing age, insert median age for that class
    for i in range(3):
        idx = np.where((df['Pclass'] == i + 1) & df['Age'].isnull())[0]
        df.loc[idx, 'Age'] = medians.values[i][0]

    # Insert missing Fare with fare for same Class and Embarked
    similar_fares = df[(df['Pclass'] == 3) & (df['Embarked'] == 'S')]['Fare']
    df['Fare'].fillna(similar_fares.median(), inplace=True)

    # Insert missing Embarked with C (most common Embarked for Class and Fare range)
    similar_embarked = df[(df['Pclass'] == 1) & (df['Fare'] >= 70) & (df['Fare'] <= 90)]['Embarked']
    df['Embarked'].fillna('C', inplace=True)

    # Insert missing Cabin with M (for 'Missing')
    df['Cabin'].fillna('M', inplace=True)
    df['Cabin'] = df['Cabin'].str[0]

    # Replace 'T' (typo?) Cabin with M (for 'Missing')
    idx = np.where(df['Cabin'] == 'T')[0]
    df.loc[idx, 'Cabin'] = 'M'

    return df

def bin_names(df):
    names = df['Name']
    last_names = []
    titles = []
    first_names = []

    for name in names:
        if ',' not in name:
            last_names.append('')
        else:
            last, name = name.split(', ', 1)
            last_names.append(last)

        if '. ' not in name:
            titles.append('')
        else:
            title, first = name.split('. ', 1)
            titles.append(title)
            first_names.append(first)

    last_names = np.array(last_names)
    titles = np.array(titles)
    first_names = np.array(first_names)

    idx = np.where(np.isin(titles, ['Capt', 'Col', 'Major']))
    titles[idx] = 'Military'

    idx = np.where(np.isin(titles, ['Don', 'Dona', 'Jonkheer', 'Lady', 'Sir', 'Master', 'the Countess']))
    titles[idx] = 'Nobility'

    idx = np.where(np.isin(titles, ['Miss', 'Mlle', 'Ms']))
    titles[idx] = 'Ms'

    idx = np.where(np.isin(titles, ['Mrs', 'Mme']))
    titles[idx] = 'Mrs'

    # print(np.unique(titles, return_counts=True))

    df['Title'] = titles

    return df

def bin_ages(df):
    bins = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80])
    df['Age_Bin'] = pd.cut(df['Age'], bins)

    return df

def bin_tickets(df):
    ticket_dict = dict(df['Ticket'].value_counts())
    df['Ticket_Count'] = df['Ticket'].map(ticket_dict)
    df['Fare_Per_Ticket'] = df['Fare'] / df['Ticket_Count']

    plt.bar(df['Fare_Per_Ticket'].value_counts().index.values, df['Fare_Per_Ticket'].value_counts())
    plt.title("Fare Per Ticket")
    plt.xlabel("Fare")
    plt.ylabel("Count")
    plt.show()

    bins = [0, 20, 40, 60, 80, 150]
    df['Fare_Bin'] = pd.cut(df['Fare_Per_Ticket'], bins)
    df['Num_Family'] = df['SibSp'] + df['Parch'] + 1

    return df