import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def load_data(file_path="penguins.csv"):
    df = pd.read_csv(file_path)
    return df


def preprocess_data(df):

    location_mapping = {"Torgersen": 0, "Biscoe": 1, "Dream": 2}

    df = df.copy()

    df["OriginLocation"] = df["OriginLocation"].map(location_mapping)

    feature_columns = [
        "CulmenLength",
        "CulmenDepth",
        "FlipperLength",
        "OriginLocation",
        "BodyMass",
    ]

    target_column = "Species"

    class_mapping = {"Adelie": 0, "Chinstrap": 1, "Gentoo": 2}

    X = df[feature_columns]
    y = df[target_column]

    train_indices, test_indices = train_test_split(
        df.index, test_size=0.4, random_state=42, stratify=y
    )

    train_df = df.loc[train_indices].copy().reset_index(drop=True)
    test_df = df.loc[test_indices].copy().reset_index(drop=True)

    species_means_dict = {}

    for species in class_mapping.keys():

        train_mask = train_df[target_column] == species
        test_mask = test_df[target_column] == species

        species_means = train_df.loc[train_mask, feature_columns].mean()

        species_means_dict[species] = species_means

        train_df.loc[train_mask, feature_columns] = train_df.loc[
            train_mask, feature_columns
        ].fillna(species_means)

        test_df.loc[test_mask, feature_columns] = test_df.loc[
            test_mask, feature_columns
        ].fillna(species_means)

    X_train = train_df[feature_columns].to_numpy(dtype=float)

    X_test = test_df[feature_columns].to_numpy(dtype=float)

    scaler_mean = X_train.mean(axis=0)
    scaler_std = X_train.std(axis=0)

    scaler_std[scaler_std == 0] = 1

    X_train = (X_train - scaler_mean) / scaler_std

    X_test = (X_test - scaler_mean) / scaler_std

    y_train = train_df[target_column].map(class_mapping).to_numpy()

    y_test = test_df[target_column].map(class_mapping).to_numpy()

    # One-Hot Encoding

    Y_train = np.eye(3)[y_train]
    Y_test = np.eye(3)[y_test]

    return (
        X_train,
        X_test,
        Y_train,
        Y_test,
        class_mapping,
        location_mapping,
        scaler_mean,
        scaler_std,
    )
