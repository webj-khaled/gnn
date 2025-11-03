#!/usr/bin/env python3

import argparse
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, PowerTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder

# Helper function for argument parser to be able to handle and parse comma-separated integers
def comma_separated_ints(value):
    """
    Parse a comma-separated string of integers.
python3 main.py --feature_file  ./test_SP1_features_2d.tsv --num_feat_names ASA,size,monomers,pH,dpairSSFCB,dpairSSFCA,dcontSSFCA,dmass,diso,dhydro --cat_feat_names SecStr --encoding onehot --target_name ddGexp --scalers PowerTransformer --loss_functions SmoothL1Loss --num_nodes 24 --learning_rates 0.005 --hidden_layers 4 --n_epochs 200 --batch_sizes 512 --dropout_rates 0.2 --activation_functions LeakyReLU --reproduce 3 --foldername TTT
    Args:
        value (str): The comma-separated string of integers.

    Returns:
        list of int: A list of parsed integers.

    Raises:
        argparse.ArgumentTypeError: If the input string cannot be converted to a list of integers.
    """
    try:
        return [int(item) for item in value.split(',')]
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"Invalid int value: {value}") from e

# Helper function for argument parser to be able to handle and parse comma-separated floats
def comma_separated_floats(value):
    """
    Parse a comma-separated string of floats.

    Args:
        value (str): The comma-separated string of floats.

    Returns:
        list of float: A list of parsed floats.

    Raises:
        argparse.ArgumentTypeError: If the input string cannot be converted to a list of floats.
    """
    try:
        return [float(item) for item in value.split(',')]
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"Invalid float value: {value}") from e

def get_instances(oname, choices, idict):
    """Parse a comma-separated string naming classes and return a list instances thereof
    
    Args:
        oname (str): option name (just for error message)
        choices (str): A list of class names
        idict (dict): mapping of a class name to an instance of the desired class
                      { 'name1': name1() ....}
    Returns:
        list of instances
    """
    r = []
    for n in choices.split(','):
        n = n.strip()
        if n in idict: 
            r.append(idict[n])
        else:
            print(n, "is not a choice for", oname)
            print(n, " choices are: \n", ','.join(list(idict.keys())))
            sys.exit()
    return r

def name_only(p):
    """
    Get the name part of a method/class (e.g. scaler)
    """
    pn = p.__str__()
    return pn[:pn.index('(')]

def reset_weights(m):
    """
    Resets the weights of trainable parameters in the given model to avoid weight spillage.

    Args:
        m: The model whose weights need to be reset.
    """
    # Iterate through all the layers in the model
    for layer in m.children():
        # Check if the layer has the method 'reset_parameters'
        if hasattr(layer, 'reset_parameters'):
            # Print a message indicating the layer whose parameters are being reset
            print(f'Reset trainable parameters of layer = {layer}')
            # Reset the parameters of the layer
            layer.reset_parameters()

# Dictionary configurations
scalers_dict = {
    'MinMaxScaler': MinMaxScaler(),
    'StandardScaler': StandardScaler(),
    'RobustScaler': RobustScaler(),
    'PowerTransformer': PowerTransformer()
}

loss_functions_dict = {
    'SmoothL1Loss': nn.SmoothL1Loss(),
    'L1Loss': nn.L1Loss(),
    'MSELoss': nn.MSELoss(),
}

activation_functions_dict = {
    'ReLU': nn.ReLU(),
    'Sigmoid': nn.Sigmoid(),
    'Tanh': nn.Tanh(),
    'LeakyReLU': nn.LeakyReLU(),
    'ELU': nn.ELU(),
    'SELU': nn.SELU(),
    'Softplus': nn.Softplus(),
    'Softsign': nn.Softsign(),
}