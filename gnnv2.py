#!/usr/bin/env python3

import sys
usage = '''...'''  # Your original usage documentation

if len(sys.argv) < 2 or (len(sys.argv) == 2 and sys.argv[1] in ['-h', '-help', '--help']):
    print(usage)
    sys.exit()

import os
import argparse
import itertools
import tempfile
import csv
import math
import time
import numpy as np
import pandas as pd
from random import randint, seed as py_seed
import torch
import torch.nn as nn
import torch.optim as optim
import copy
from pickle import dump, load
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, PowerTransformer
# Import our modular components
from gnn_utils import (
    comma_separated_ints, comma_separated_floats, get_instances, name_only,
    reset_weights, scalers_dict, loss_functions_dict, activation_functions_dict
)    
# Convert comma-separated strings from command line into lists of integers/floats , Convert string names from command line into actual class instances, 
# Reset neural network weights between cross-validation folds to prevent contamination, Centralized configuration: All available options defined in one place



from gnn_preproc import (
    get_num_data_df, get_raw_cat_data_df, get_encoded_cat_data_df, prepare_features
)
# Safely extract numerical features from DataFrame, Extract categorical columns before encoding, Handles both one-hot and ordinal encoding in one function, Comprehensive feature preparation function
#
from gnn_model import LinearNet
# Encapsulates the entire neural network architecture

from gnn_training import BestLossData, train_model
# Centralized storage of best model parameters and metrics



# Create argument parser object
parser = argparse.ArgumentParser()

# Add arguments to the parser (using the helper functions from gnn_utils)
parser.add_argument('--mode', type=str, choices=['train','test','predict'], default='train', help='Script mode')
parser.add_argument('--feature_file', type=str, default='./features351.csv', help='Path to the feature file')
parser.add_argument('--num_feat_names', type=str, default='hydrophobicity,maxASA,cont_CA_6,cont_CA_7,cont_CA_8,cont_CA_9,cont_CA_10,cont_CA_11,cont_CA_12,cont_CB_6,cont_CB_7,cont_CB_8,cont_CB_9,cont_CB_10,cont_CB_11,cont_CB_12', help='Comma-separated list of numerical feature names')
parser.add_argument('--cat_feat_names', type=str, default='oneLetterCode,SS', help='Comma-separated list of categorical feature names')
parser.add_argument('--target_name', type=str, default='ASA', help='Target variable name')
parser.add_argument('--encoding', type=str, choices=['onehot','ordinal'],default='onehot', help='Encoding method (ordinal/onehot)')
parser.add_argument('--batch_sizes', type=comma_separated_ints, default=[16, 32, 64, 128, 256], help='Batch size')
parser.add_argument('--learning_rates', type=comma_separated_floats, default=[0.0001, 0.001, 0.01], help='Learning rate')
parser.add_argument('--n_folds', type=int, default=5, help='Number of folds for kfold cross validation')
parser.add_argument('--n_epochs', type=comma_separated_ints, default=[50, 100, 150, 200, 300, 500], help='Number of epochs')
parser.add_argument('--hidden_layers', type=comma_separated_ints, default=[1, 2, 3], help='Number of hidden layers')
parser.add_argument('--dropout_rates', type=comma_separated_floats, default=[0.0],  help='Add dropout layer if > 0 for each hidden layer, rate is 0<=r<1, default [0.0]')
parser.add_argument('--num_nodes', type=comma_separated_ints, default=[16, 24, 32], help='Number of nodes in each hidden layer')
parser.add_argument('--net_shape', type=str, choices=['grow','rectangle','shrink'],default='rectangle',help='shape of hidden layers')
parser.add_argument('--scalers', type=str, default='RobustScaler, StandardScaler, MinMaxScaler, PowerTransformer', help='Scaler function')
parser.add_argument('--loss_functions', type=str, default='SmoothL1Loss, L1Loss, MSELoss', help='Loss functions')
parser.add_argument('--model_file', type=str, default='./best_model.pt', help='Path to the trained model file')
parser.add_argument('--pickled_scaler', type=str, default='./best_scaler.pkl', help='Path to the pickled scaler file')
parser.add_argument('--pickled_encoder', type=str, default='./best_encoder.pkl', help='Path to the pickled encoding file')
parser.add_argument('--reproduce', type=int, default=None, help='Set random seed for reproducibility, default is None')
parser.add_argument('--activation_functions', type=str, default='ReLU,Sigmoid,Tanh,LeakyReLU,ELU,SELU,Softplus,Softsign', help='Comma-separated list of activation functions')
parser.add_argument('--test_size', type=float, default=0.2, help='size of the test set in test mode')
parser.add_argument('--silent', action='store_true', help = 'Reduce prints')
parser.add_argument('--foldername',type=str, default='')

# Parse the arguments
args = parser.parse_args()

# Set random seed for reproducibility
random_seed = 42
if args.reproduce is not None:
    torch.use_deterministic_algorithms(True)
    random_seed = args.reproduce
    py_seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)

# Get instances for scalers, loss functions, and activation functions
scalers = get_instances('scalers', args.scalers, scalers_dict)
loss_functions = get_instances('loss_functions', args.loss_functions, loss_functions_dict)
activation_functions = get_instances('activation_functions', args.activation_functions, activation_functions_dict)

# Create folder to store training results
def create_training_folder(folder_prefix="training_"):
    return tempfile.mkdtemp(prefix=folder_prefix, dir=os.getcwd())

def check_scaler_for_preprocessing(scaler, file):
    """Write information about the scaler used for preprocessing into a file."""
    if isinstance(scaler, RobustScaler):
        file.write("\nSCALE:")
        file.write(str(list(scaler.scale_)))
        file.write("\nCENTER:")
        file.write(str(list(scaler.center_)))
        file.write("\nFORMULA: x_scaled = (x_init-center) / scale\n")
    elif isinstance(scaler, StandardScaler):
        file.write("\nSCALE: ")
        file.write(str(list(scaler.scale_)))
        file.write("\nMEAN: ")
        file.write(str(list(scaler.mean_)))
        file.write("\nFORMULA: x_scaled = (x_init-mean) / scale")
    elif isinstance(scaler, MinMaxScaler):
        file.write("\nSCALE: ")
        file.write(str(list(scaler.scale_)))
        file.write("\nMIN: ")
        file.write(str(list(scaler.min_)))
        file.write("\nFORMULA: x_scaled = (x_init * scale) + min\n")
    elif isinstance(scaler, PowerTransformer):
        file.write("\nLAMBDAS: ")
        file.write(str(list(scaler.lambdas_)))
        file.write("\nMEAN: ")
        file.write(str(list(X_train_mean)))
        file.write("\nSTD: ")
        file.write(str(list(X_train_std)))
        file.write("\nFORMULA: x_scaled = (x_transformed - mean) / std")
        file.write("\n*Mean and STD refer to the transformed values.\n")

############################################    PREDICTION MODE    ############################################

if args.mode == 'predict':
    # Load the scaler and encoder
    scaler = load(open(args.pickled_scaler, 'rb'))
    encoder = load(open(args.pickled_encoder, 'rb'))
    
    # Load the trained model
    model = torch.jit.load(args.model_file)

    # Read feature file
    data = pd.read_csv(args.feature_file, delimiter="\t")
    
    # Use preprocessing functions from gnn_preproc
    num_data = get_num_data_df(data, args.num_feat_names.split(','))
    cat_data_raw = get_raw_cat_data_df(data, args.cat_feat_names.split(','))
    
    # Transform categorical features
    enc_cat_data = encoder.transform(cat_data_raw)
    cat_data = pd.DataFrame(enc_cat_data, columns=encoder.get_feature_names_out(args.cat_feat_names.split(',')))
    
    # Concatenate and preprocess
    all_feat_data = pd.concat([num_data, cat_data], axis=1)
    X_pred_raw = all_feat_data.values
    X_pred_scaled = scaler.transform(X_pred_raw)
    X_pred_tensor = torch.tensor(X_pred_scaled, dtype=torch.float32)

    # Predict
    with torch.no_grad():
        model.eval()
        y_pred = model(X_pred_tensor)

    # Save predictions
    predictions = y_pred.numpy()
    data['prediction'] = predictions
    ofn = 'pred_' + os.path.split(args.feature_file)[-1]
    data.to_csv(ofn, sep='\t', index=False)
    sys.exit()

###############################################################################################################

# For train and test modes, continue with data preparation
data = pd.read_csv(args.feature_file, delimiter="\t")
initial_feat_file_cols = data.columns.to_list()

# Use the comprehensive preprocessing function from gnn_preproc
all_features, num_data, cat_data_encoded, ordinal_mappings, onehot_mappings, encoder = prepare_features(
    data, 
    args.num_feat_names.split(','), 
    args.cat_feat_names.split(','), 
    args.encoding
)

# Calculate number of features and prepare targets
num_of_features = len(all_features.columns.to_list())
X = all_features.values
y = data[args.target_name].values

# Create y_fake array for tracking indexes
y_fake = np.arange(len(y))

# Determine train size based on mode
if args.mode == 'train':
    tr_sz = len(X) - 1
elif args.mode == 'test':
    if args.test_size > 0 and args.test_size < 1:
        tr_sz = 1.0 - args.test_size
    else:
        tr_sz = len(X) - int(args.test_size)
        if tr_sz <= 0:
            print(f'test_size {args.test_size} exceeds data set size {len(X)}')
            sys.exit()

# Split data
i_train, i_test, _, _ = train_test_split(y_fake, y_fake, train_size=tr_sz, random_state=random_seed)
X_train_raw = X[i_train]
X_test_raw = X[i_test]
y_train = y[i_train]
y_test = y[i_test]

# If in test mode, use specific parameters
if args.mode == 'test':
    scalers = [scalers[0]]
    loss_functions = [loss_functions[0]]
    learning_rates = [learning_rates[0]]
    batch_sizes = [args.batch_sizes[0]]
    n_epochs = [args.n_epochs[0]]
    num_nodes = [args.num_nodes[0]]
    hidden_layers = [args.hidden_layers[0]]
    dropout_rates = [args.dropout_rates[0]]
    activation_functions = [activation_functions[0]]

# Initialize KFold
kf = KFold(n_splits=args.n_folds, shuffle=True, random_state=random_seed)

############################################    TRAINING CYCLE    ############################################

# Store best results
overall_best = BestLossData()

# Create output folder
if args.foldername == '':
    foldername = create_training_folder()
else:
    foldername = os.path.join(os.getcwd(), args.foldername)
    os.makedirs(foldername, exist_ok=True)

# Save arguments
argsf = os.path.join(foldername, "args.txt")
with open(argsf, 'w') as af:
    print(' '.join(sys.argv), file=af)

last_best_loss = float('inf')

# Training loop
for scaler in scalers:
    # Scale the data
    if isinstance(scaler, PowerTransformer):
        scaler = PowerTransformer(method="yeo-johnson", standardize=False)
        scaler.fit(X_train_raw)
        X_train = scaler.transform(X_train_raw)
        X_test = scaler.transform(X_test_raw)
        X_train_np = np.array(X_train)
        X_train_mean = np.mean(X_train_np, axis=0)
        X_train_std = np.std(X_train_np, axis=0)
        scaler = PowerTransformer(method="yeo-johnson", standardize=True)
        scaler.fit(X_train_raw)
        X_train = scaler.transform(X_train_raw)
        X_test = scaler.transform(X_test_raw)
    else:
        scaler.fit(X_train_raw)
        X_train = scaler.transform(X_train_raw)
        X_test = scaler.transform(X_test_raw)

    # Convert to tensors
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)

    # Hyperparameter loop
    for n_midlayers, midlayer_nodes, batch_size, loss_function, learning_rate, epochs, activation_function, dropout_rate in itertools.product(
            args.hidden_layers, args.num_nodes, args.batch_sizes, loss_functions, args.learning_rates, 
            args.n_epochs, activation_functions, args.dropout_rates):

        print("RUN", scaler, n_midlayers, midlayer_nodes, batch_size, loss_function, learning_rate, epochs, activation_function, dropout_rate)
        
        # Initialize model using gnn_model
        model = LinearNet(
            input_size=num_of_features,
            num_hid_layers=n_midlayers,
            layers_size=midlayer_nodes,
            output_size=1,
            hl_shape=args.net_shape,
            activation=activation_function,
            dropout=dropout_rate
        )

        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        best_loss_per_fold = [float('inf')] * args.n_folds
        val_losses_per_fold = [[] for _ in range(args.n_folds)]
        assoc_pcc_per_fold = [0.0] * args.n_folds
        
        # Cross-validation folds
        for fold, (train_index, val_index) in enumerate(kf.split(X_train)):
            if not args.silent:
                print(f"Fold {fold + 1}")
                print("-------")

            # Split data for this fold
            X_fold_train, X_fold_val = X_train[train_index], X_train[val_index]
            y_fold_train, y_fold_val = y_train_tensor[train_index], y_train_tensor[val_index]

            # Reset weights using function from gnn_utils
            model.apply(reset_weights)

            # Train model (you could use the train_model function from gnn_training here)
            batch_starts = torch.arange(0, len(X_fold_train), batch_size)
            
            for epoch in range(epochs):
                # Training code (similar to original)
                model.train()
                for start in batch_starts:
                    X_batch = X_fold_train[start:start+batch_size]
                    y_batch = y_fold_train[start:start+batch_size]
                    y_pred = model(X_batch)
                    loss = loss_function(y_pred, y_batch)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                # Validation
                model.eval()
                y_pred = model(X_fold_val)
                y_actual_flat = y_fold_val.detach().numpy().flatten()
                y_preds_flat = y_pred.detach().numpy().flatten()
                pearson_corr, _ = pearsonr(y_actual_flat, y_preds_flat)
                
                loss_val = float(loss_function(y_pred, y_fold_val))
                if not args.silent: print(f'Epoch {epoch+1}/{epochs}, Loss: {loss_val}')
                val_losses_per_fold[fold].append(loss_val)
                
                if loss_val < best_loss_per_fold[fold]: 
                    best_loss_per_fold[fold] = loss_val
                    assoc_pcc_per_fold[fold] = pearson_corr
                
                # Track best overall model
                if loss_val < overall_best.loss_val:
                    overall_best.loss_val = loss_val
                    overall_best.weights = copy.deepcopy(model.state_dict())
                    overall_best.epoch = epoch
                    overall_best.loss_function = loss_function
                    overall_best.optimizer = optimizer
                    overall_best.scaler = scaler
                    overall_best.fold = fold
                    overall_best.batch_size = batch_size
                    overall_best.lr = learning_rate
                    overall_best.dropout_rate = dropout_rate
                    overall_best.n_epochs = epochs
                    overall_best.hidden_layers = n_midlayers
                    overall_best.num_nodes = midlayer_nodes
                    overall_best.encoder = encoder
                    overall_best.fold = fold + 1
                    overall_best.activation_function = activation_function
                    overall_best.assoc_val_pcc = pearson_corr

        if overall_best.loss_val < last_best_loss:
            last_best_loss = overall_best.loss_val
            overall_best.val_losses_per_fold = val_losses_per_fold[overall_best.fold-1]

# Save best model and preprocessing artifacts
finalmodel = LinearNet(
    input_size=num_of_features,
    num_hid_layers=overall_best.hidden_layers,
    layers_size=overall_best.num_nodes,
    output_size=1,
    hl_shape=args.net_shape,
    activation=overall_best.activation_function,
    dropout=overall_best.dropout_rate
)
finalmodel.load_state_dict(overall_best.weights)

# Save traced model
finalmodel.eval()  # Ensure model is in eval mode
example = X_test[randint(0, len(X_test)-1)]
traced_script_module = torch.jit.trace(finalmodel, example)
traced_model_path = os.path.join(foldername, "best_model.pt")
traced_script_module.save(traced_model_path)

# Save scaler and encoder
scaler_path = os.path.join(foldername, "best_scaler.pkl")
encoder_path = os.path.join(foldername, "best_encoder.pkl")
dump(overall_best.scaler, open(scaler_path, 'wb'))
dump(overall_best.encoder, open(encoder_path, 'wb'))

# Save preprocessing details
scalerfile = os.path.join(foldername, "preprocessing.txt")
with open(scalerfile, 'w') as sf:
    sf.write("FEATURE ORDER: ")
    sf.write(str(data[args.num_feat_names.split(',') + args.cat_feat_names.split(',')].columns.to_list()))
    sf.write("\nORDINAL_MAPS: ")
    sf.write(str(ordinal_mappings))
    sf.write("\nONEHOT_MAPS: ")
    sf.write(str(onehot_mappings))
    check_scaler_for_preprocessing(overall_best.scaler, sf)

# Save best hyperparameters
besthyperparams = os.path.join(foldername, "best_hyperparameters.txt")
with open(besthyperparams, 'w') as of:
    overall_best.print_vals(of)

ofn = os.path.join(foldername, "best_args_for_test_pred.txt")
with open(ofn, 'w') as of:
    overall_best.print_test_pred_args(of, args, foldername)

if args.mode == 'train':
    sys.exit()

###############################################################################################################

###############################################    TEST MODE    ############################################### 

elif args.mode == 'test':
    import matplotlib.pyplot as plt
    import shap
    
  #need to scale first with "best" scaler
    X_test = overall_best.scaler.transform(X_test_raw)
    X_test = torch.tensor(X_test, dtype=torch.float32)

    #print("BOL",overall_best.val_losses_per_fold,overall_best.fold,overall_best.loss_val)
    plt.xlabel('epoch')
    plt.ylabel('validation loss')
    plt.plot(np.arange(1,len(overall_best.val_losses_per_fold)+1),overall_best.val_losses_per_fold)
    plt.show()
    
    
    # Set the model to evaluation mode and perform inference without gradient tracking
    finalmodel.eval()
    with torch.no_grad():

        y_actual = []
        y_preds = []

        # Create csv file to save initial data and their predictions
        #csv_file = f'preds_output_{batch_sizes}_{learning_rates}_{n_epochs}_{hidden_layers}_{num_nodes}.csv'
        csv_file = f'preds_output_{foldername.split("_")[1]}.csv'
        
        with open(csv_file, 'w', newline='') as file:
            writer = csv.writer(file, delimiter='\t')

            # Define header containing initial column titles plus "y_preds"
            header = initial_feat_file_cols + ['y_preds']
            
            # Write header on file
            writer.writerow(header)

            # Iterate through X_test dataset
            for i in range(len(X_test)):

                # Extract a single raw sample from the test set
                X_sample_raw = X_test_raw[i: i+1]
                # Extract the corresponding scaled test sample
                X_test_scaled = X_test[i: i+1]

                # Perform forward pass to get prediction
                y_pred = finalmodel(X_test_scaled)

                # Store actual and predicted values
                y_actual.append(y_test[i])
                y_preds.append(y_pred.item())

                # Convert raw test sample to a list
                x_sample_list = X_sample_raw[0].tolist()

                # Get the index of the current test sample
                idx = i_test[i]
                # Get the corresponding row from the original data
                row = data.iloc[idx].values.tolist()

                # Append the predicted value to the row
                complete_row = row + [float(y_pred.item())]

                # Write the complete row to the CSV file
                writer.writerow(complete_row)
                    
    # Load the CSV file into a DataFrame
    df = pd.read_csv(csv_file, delimiter="\t")

    # Extract the predicted values from the DataFrame
    predicted_values = df['y_preds']
    # Flatten the actual and predicted values lists
    y_actual_flat = np.ravel(y_actual)
    y_preds_flat = np.ravel(y_preds)

    # Calculate the Pearson correlation coefficient
    pearson_corr , _  = pearsonr(y_actual_flat, y_preds_flat)
    spearman_corr, _  = spearmanr(y_actual_flat, y_preds_flat)
    
    # Add the Pearson correlation as text to the plot
    plt.text(max(y_actual_flat), max(y_preds_flat),
             f'Pearson  Corr.: {pearson_corr:.2f}\n' +
             f'Spearman Corr.: {spearman_corr:.2f}',
             ha='right', va='top')

    # Create a scatter plot of the actual vs predicted values
    plt.scatter(y_actual, y_preds)
    plt.xlabel('y_actual')
    plt.ylabel('y_preds')
    plt.title('Scatter Plot of y_actual vs y_preds')

    # Fit a trend line to the data
    z = np.polyfit(y_preds_flat, y_actual_flat, 1)
    p = np.poly1d(z)
    # Plot the trend line
    plt.plot(y_preds_flat, p(y_preds_flat), color='black', label=f'Trend line: {z[0]:.2f}x + {z[1]:.2f}')

    # Add a legend to the plot
    plt.legend()
    # Display the plot
    plt.show()

    # Disable JIT compilation for Numba
    os.environ["NUMBA_DISABLE_JIT"] = "1"

   # Wrap the linear regression model with a PyTorch wrapper
    def model_func(input_data):
        # Convert input_data to tensor if necessary
        input_tensor = torch.tensor(input_data, dtype=torch.float32)
        
        # Forward pass through the model
        finalmodel.eval()  # Set the model to evaluation mode
        with torch.no_grad():
            output = finalmodel(input_tensor)
        
        # Return the output tensor
        return output.numpy()


    # Create DataFrames from numpy arrays
    ###RM X_train_df = pd.DataFrame(X_train_raw)
    X_test_df = pd.DataFrame(X_test)

    # Get feature columns names for SHAP grph
    feature_names = all_features.columns.to_list()
    
    # Define number of samples for SHAP values calculation
    K=50
    bg = shap.sample(X_test_df, K)

    # Initialize the SHAP explainer with the wrapped PyTorch model
    explainer = shap.KernelExplainer(model_func, bg)
    
    # Compute SHAP values
    shap_values = explainer.shap_values(bg)

    #shap_values come as K x nfeatures x 1 , but summary plot wants K x nfeatures
    shap_values=shap_values.reshape((shap_values.shape[0],shap_values.shape[1]))
    
    # Visualize the SHAP values
    shap.summary_plot(shap_values, bg, feature_names)

    # plt.plot(idx, y_preds, label='Predictions')
    # plt.plot(idx, y_actual, label='Actual Values')
    # plt.xlabel('Index (i)')
    # plt.ylabel('ASA Values')
    # plt.title('Predictions vs Actual Values')
    # plt.legend()
    # plt.show()


###############################################################################################################  