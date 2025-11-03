#!/usr/bin/env python3

import pandas as pd
import numpy as np
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder

def get_num_data_df(data, num_feat_names):
    """
    Extracts numerical feature columns from the data DataFrame based on specified column names.

    Args:
        data (DataFrame): The DataFrame containing the data.
        num_feat_names (list): A list of numerical feature column names.

    Returns:
        DataFrame: A DataFrame containing only the specified numerical feature columns.
    """
    if len(num_feat_names) > 0:
        missing_columns = [col for col in num_feat_names if col not in data.columns]
        if missing_columns:
            print("Numerical columns missing in data file:", missing_columns)
        else:
            # Proceed with selecting columns for numerical features
            num_data = data[num_feat_names]
    else: 
        num_data = pd.DataFrame()
    return num_data

def get_raw_cat_data_df(data, cat_feat_names):
    """
    Extracts raw categorical feature columns from the data DataFrame based on specified column names.

    Args:
        data (DataFrame): The DataFrame containing the data.
        cat_feat_names (list): A list of raw categorical feature column names.

    Returns:
        DataFrame: A DataFrame containing only the specified raw categorical feature columns.
    """
    if len(cat_feat_names) > 0:
        missing_columns = [col for col in cat_feat_names if col not in data.columns]
        if missing_columns:
            print("Categorical columns missing in data file:", missing_columns)
        else:
            # Proceed with selecting columns for numerical features
            raw_cat_data = data[cat_feat_names]
    else: 
        raw_cat_data = pd.DataFrame()
    return raw_cat_data

def get_encoded_cat_data_df(data, cat_feat_names, encoding):
    """
    Extracts encoded categorical feature columns from the data DataFrame based on specified column names.

    Args:
        data (DataFrame): The DataFrame containing the data.
        cat_feat_names (list): A list of categorical feature column names.

    Returns:
        DataFrame: A DataFrame containing encoded categorical features.
        dict: A dictionary mapping each categorical feature column to its ordinal encoding.
        dict: A dictionary mapping each categorical feature column to its one-hot encoding.
        OneHotEncoder: The fitted OneHotEncoder object.
    """
    # Initialize empty ordinal and one-hot mappings
    ordinal_mappings = {}
    onehot_mappings = {}
    
    if len(cat_feat_names) > 0:
        # Define Ordinal Encoding for categorical values
        if encoding == "ordinal":
            encoder = OrdinalEncoder()
            
            # Fit and transform categorical features
            cat_data_encoded = encoder.fit_transform(data[cat_feat_names])

            # Create ordinal mappings for each categorical feature
            for i, feature in enumerate(cat_feat_names):
                ordinal_mappings[feature] = {label: index for index, label in enumerate(encoder.categories_[i])}

            # Create DataFrame for encoded categorical features
            cat_data = pd.DataFrame(cat_data_encoded, columns=cat_feat_names)

        # Define One Hot Encoding for categorical values
        elif encoding == "onehot":
            encoder = OneHotEncoder(sparse_output=False)

            # Fit and transform categorical features
            cat_data_encoded = encoder.fit_transform(data[cat_feat_names])
                
            # Convert the encoded data into a DataFrame
            cat_data = pd.DataFrame(cat_data_encoded, columns=encoder.get_feature_names_out(cat_feat_names))

            # Get the one-hot encoded feature names
            one_hot_feature_names = encoder.get_feature_names_out(cat_feat_names)

            # Create one-hot mappings for each categorical feature
            for fn in cat_feat_names: 
                onehot_mappings[fn] = []
            for n in one_hot_feature_names:
                for fn in cat_feat_names:
                    if n.startswith(fn+"_"): 
                        onehot_mappings[fn].append(n.replace(fn+"_", ""))
    else:
        # If no categorical feature titles were specified, create empty categorical features dataframe
        cat_data = pd.DataFrame()
        encoder = None
    
    return cat_data, ordinal_mappings, onehot_mappings, encoder

def prepare_features(data, num_feat_names, cat_feat_names, encoding_method):
    """
    Main function to prepare all features (numerical + encoded categorical)
    
    Args:
        data: DataFrame containing all data
        num_feat_names: List of numerical feature names
        cat_feat_names: List of categorical feature names  
        encoding_method: Encoding method ('onehot' or 'ordinal')
        
    Returns:
        tuple: (all_features, num_data, cat_data_encoded, ordinal_mappings, onehot_mappings, encoder)
    """
    # Extract numerical features
    num_data = get_num_data_df(data, num_feat_names)
    
    # Extract and encode categorical features
    cat_data_encoded, ordinal_mappings, onehot_mappings, encoder = get_encoded_cat_data_df(
        data, cat_feat_names, encoding_method
    )
    
    # Concatenate all features
    all_features = pd.concat([num_data, cat_data_encoded], axis=1)
    
    return all_features, num_data, cat_data_encoded, ordinal_mappings, onehot_mappings, encoder