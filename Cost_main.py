# ---------------------------------------------------------
#Import Library
import numpy as np
import pandas as pd
from sklearn import preprocessing
import random as r
import copy
import time
from tqdm import tqdm


import tensorflow as tf
from keras.models import Model
from keras.layers import Input, Dense, concatenate, Flatten, Dropout
from keras.layers import LSTM, Bidirectional, GRU
from keras.layers import Layer         
from keras.utils import plot_model
import tensorflow.keras.backend as K
from matplotlib import pyplot


from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr 
import scipy.stats as stats
from scipy.special import expit


import random
import matplotlib.pyplot as plt
# ---------------------------------------------------------


# ---------------------------------------------------------
# Load Data
raw_csv_data = pd.read_csv(r"Cost_Building.csv")
df = raw_csv_data.copy()

# Normalize
x = df.values  # returns a numpy array
min_max_scaler = preprocessing.MinMaxScaler()
x_scaled = min_max_scaler.fit_transform(x)
df = pd.DataFrame(x_scaled)

n = df.shape[0]

train_end = int(n * 0.6)
val_end = int(n * 0.8)

train_dataset = df.iloc[:train_end, :]
val_dataset = df.iloc[train_end:val_end, :]
test_dataset = df.iloc[val_end:, :]

print(train_dataset.shape, val_dataset.shape, test_dataset.shape)

# Split Time-independent Variables Input for NN
train_xi = train_dataset.iloc[:, 0:8]
val_xi = val_dataset.iloc[:, 0:8]
test_xi = test_dataset.iloc[:, 0:8]

print(train_xi.shape, val_xi.shape, test_xi.shape)

# Split Time-dependent Variables Input for BiGRU
train_xg = train_dataset.iloc[:, 8:103]
val_xg = val_dataset.iloc[:, 8:103]
test_xg = test_dataset.iloc[:, 8:103]

print(train_xg.shape, val_xg.shape, test_xg.shape)

# Reshape input data dimension from 2D to 3D for BiGRU input
train_xd = train_xg.values.reshape(train_xg.shape[0], 5, 19)  # (batch size, timesteps, features)
test_xd = test_xg.values.reshape(test_xg.shape[0], 5, 19) 
val_xd = val_xg.values.reshape(val_xg.shape[0], 5, 19)    # (batch size, timesteps, features)
print(train_xd.shape, test_xd.shape,val_xd.shape)

# Output or Target Variable
train_y = train_dataset.iloc[:, 0]
val_y = val_dataset.iloc[:, 0]
test_y = test_dataset.iloc[:, 0]

print(train_y.shape, val_y.shape, test_y.shape)
# ---------------------------------------------------------


# ---------------------------------------------------------
# Custom Attention Layer (for BiGRU output)
class Attention(Layer):
    def __init__(self, attention_dim, **kwargs):
        self.attention_dim = attention_dim
        super(Attention, self).__init__(**kwargs)

    def build(self, input_shape):
        # input_shape: (batch, timesteps, features)
        self.W = self.add_weight(
            name='att_weight',
            shape=(input_shape[-1], self.attention_dim),
            initializer='glorot_uniform',
            trainable=True
        )
        self.b = self.add_weight(
            name='att_bias',
            shape=(self.attention_dim,),
            initializer='zeros',
            trainable=True
        )
        self.u = self.add_weight(
            name='att_u',
            shape=(self.attention_dim, 1),
            initializer='glorot_uniform',
            trainable=True
        )
        super(Attention, self).build(input_shape)

    def call(self, x):
        # x shape: (batch, timesteps, features)
        uit = K.tanh(K.dot(x, self.W) + self.b)          # (batch, timesteps, attention_dim)
        ait = K.dot(uit, self.u)                         # (batch, timesteps, 1)
        ait = K.softmax(ait, axis=1)                     # attention weights over timesteps
        weighted_input = x * ait                         # (batch, timesteps, features)
        output = K.sum(weighted_input, axis=1)           # (batch, features)
        return output

    def compute_output_shape(self, input_shape):
        # (batch, features)
        return (input_shape[0], input_shape[-1])

# ---------------------------------------------------------


# ---------------------------------------------------------
# OMA – Hyperparameter Optimization
def objfun(x):
    nn_neurons = int(x[0])
    bigru_units = int(x[1])
    nn_dense_neurons = int(x[2])
    bigru_dense_neurons = int(x[3])
    nn_dropout_rate = x[4]
    bigru_dropout_rate = x[5]
    lr = x[6]
    attention_dim = int(x[7])   # <-- NEW: attention size tuned by OMA

    # NN-BiGRU Model with Attention

    # BiGRU branch
    gru_input = Input(shape=(train_xd.shape[1], train_xd.shape[2]), name='Left_input')
    gru_layer = Bidirectional(GRU(bigru_units, activation='tanh', return_sequences=True))(gru_input)
    gru_layer = Dropout(bigru_dropout_rate)(gru_layer)
    # second BiGRU still present, now also returning sequences for attention
    gru_layer = Bidirectional(GRU(bigru_units, activation='tanh', return_sequences=True))(gru_layer)
    gru_layer = Dropout(bigru_dropout_rate)(gru_layer)

    # Attention over BiGRU outputs
    att_out = Attention(attention_dim)(gru_layer)
    gru_dense = Dense(bigru_dense_neurons, activation='linear')(att_out)

    # NN branch
    dnn_input = Input(shape=(train_xi.shape[1],), name='Right_input')
    dnn_layer = Dense(nn_neurons, activation='relu')(dnn_input)
    dnn_layer = Dropout(nn_dropout_rate)(dnn_layer)
    dnn_layer = Dense(nn_neurons, activation='relu')(dnn_layer)
    dnn_layer = Dropout(nn_dropout_rate)(dnn_layer)
    dnn_dense = Dense(nn_dense_neurons, activation='linear')(dnn_layer)

    # Concatenate branches
    concat = concatenate([gru_dense, dnn_dense], name='Concatenate')
    final_model_output = Dense(1, activation='sigmoid')(concat)
    final_model = Model(inputs=[gru_input, dnn_input], outputs=final_model_output,
                        name='Final_output')

    # Train the model and return val_loss as objective function
    final_model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss='mse')
    callback = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=100)
    history = final_model.fit(
        [train_xd, train_xi], train_y,
        epochs=1000,
        batch_size=train_y.shape[0],
        validation_data=([val_xd, val_xi], val_y),
        shuffle=False,
        verbose=0,
        callbacks=[callback]
    )
    

    K.clear_session()
    fit = np.min(history.history['val_loss'])
    return fit

def rangeCheck(x):
    for i in range(0, x.size):
        if x[i] < Lb[i]:
            x[i] = Lb[i]
        if x[i] > Ub[i]:
            x[i] = Ub[i]
# ---------------------------------------------------------


# ---------------------------------------------------------
# number of variables 
nVar = 8
# (nn_neurons, gru_units, nn_dense_neurons, bigru_dense_neurons,
#  nn_dropout_rate, bigru_dropout_rate, lr, attention_dim)
Ub = np.asarray([200, 100, 20, 20, 0.5, 0.5, 0.1, 64])    
Lb = np.asarray([5,   5,   1,  1,  0.0, 0.0, 0.0001, 4])  
maxiter = 50   # maximum iteration
npop = 10      # number of population

#1 Naked eye phase
x = np.zeros((npop, nVar))
fit = np.zeros((npop, 1))
x[0, ] = np.random.rand(1, nVar)
for i in range(1, npop):
    x[i, ] = x[i - 1, ] * (1 - x[i - 1, ])

A = []
for i in tqdm(range(npop), desc="Loading..."):
    x[i, ] = Lb + x[i, ] * (Ub - Lb)
    fit[i, ] = objfun(x[i, ])

#OMA Main Loop
for it in range(0, maxiter):
    idx = np.argmin(fit)
    bestsol = x[idx, ]
    bestmag = fit[idx, ]
#     print("Iter {}: {}".format(it,bestmag))
    for i in tqdm(range(npop), desc="Loading..."):
        #2 Objective Lens Phase
        xnew = bestsol + np.random.rand(nVar) * 1.4 * (x[i, ])
        rangeCheck(xnew)
        fitnew = objfun(xnew)
        if fitnew < fit[i, ]:
            fit[i, ] = fitnew
            x[i, ] = xnew

        #3 Eyepiece phase
        j = r.randrange(0, npop)
        while j == i:
            j = r.randrange(0, npop)
        if fit[i, ] >= fit[j, ]:
            space = x[j, ] - x[i, ]
        else:
            space = x[i, ] - x[j, ]
        xnew = x[i, ] + np.random.rand(nVar) * (0.55 * space)
        rangeCheck(xnew)
        fitnew = objfun(xnew)
        if fitnew < fit[i, ]:
            fit[i, ] = fitnew
            x[i, ] = xnew
    A.append(bestmag[0])  # record the best fitness

idx = np.argmin(fit)
bestsol = x[idx, ]
bestmag = fit[idx, ]
# Plot the objective value for each generation
fig = plt.figure()
plt.plot(A)
fig.suptitle('OMA')
plt.xlabel('Iteration')
plt.ylabel('Objective function value')


print("MSE = {:.6f}".format(bestmag[0]))
print(' ')
print("Optimal Parameters:")
print("NN Number of Neurons           = {:.0f}".format(int(bestsol[0])))
print("BiGRU Number of Units          = {:.0f}".format(int(bestsol[1])))
print("NN Dense Number of Neurons     = {:.0f}".format(int(bestsol[2])))
print("BiGRU Dense Number of Neurons  = {:.0f}".format(int(bestsol[3])))
print("NN Dropout Rate                = {:.4f}".format(bestsol[4]))
print("BiGRU Dropout Rate             = {:.4f}".format(bestsol[5]))
print("Learning Rate                  = {:.4f}".format(bestsol[6]))
print("Attention Dimension            = {:.0f}".format(int(bestsol[7])))  # <-- NEW

# These are the actual optimal dropout rate and learning rate value used in Optimized Inference Model
print("NN Dropout Rate     = ", bestsol[4])
print("BiGRU Dropout Rate  = ", bestsol[5])
print("Learning Rate       = ", bestsol[6])
print("Attention Dimension = ", int(bestsol[7]))
# ---------------------------------------------------------


# Convergence Curve (OMA)
plt.figure(figsize=(7,5))
plt.plot(A, linewidth=2)
plt.xlabel('Iteration')
plt.ylabel('Validation MSE')
plt.title('OMA Convergence Curve for Hyperparameter Optimization')
plt.grid(True)
plt.tight_layout()
plt.show()
# ---------------------------------------------------------


# ---------------------------------------------------------
# Build Final NN–BiGRU–Attention Model using bestsol
nn_neurons = int(bestsol[0])
bigru_units = int(bestsol[1])
nn_dense_neurons = int(bestsol[2])
bigru_dense_neurons = int(bestsol[3])
nn_dropout_rate = bestsol[4]
bigru_dropout_rate = bestsol[5]
lr = bestsol[6]
attention_dim = int(bestsol[7])

# NN-BiGRU Model

# BiGRU with Attention
gru_input = Input(shape=(train_xd.shape[1], train_xd.shape[2]), name='Left_input')
gru_layer = Bidirectional(GRU(bigru_units, activation='tanh', return_sequences=True))(gru_input)
gru_layer = Dropout(bigru_dropout_rate)(gru_layer)
gru_layer = Bidirectional(GRU(bigru_units, activation='tanh', return_sequences=True))(gru_layer)
gru_layer = Dropout(bigru_dropout_rate)(gru_layer)
att_out = Attention(attention_dim)(gru_layer)
gru_dense = Dense(bigru_dense_neurons, activation='linear')(att_out)

# NN branch
dnn_input = Input(shape=(train_xi.shape[1]), name='Right_input')
dnn_layer = Dense(nn_neurons, activation='relu')(dnn_input)
dnn_layer = Dropout(nn_dropout_rate)(dnn_layer)
dnn_layer = Dense(nn_neurons, activation='relu')(dnn_layer)
dnn_layer = Dropout(nn_dropout_rate)(dnn_layer)
dnn_dense = Dense(nn_dense_neurons, activation='linear')(dnn_layer)

# Combine the output using Concatenation (concat layer)
concat = concatenate([gru_dense, dnn_dense], name='Concatenate')
final_model_output = Dense(1, activation='sigmoid')(concat)
final_model = Model(inputs=[gru_input, dnn_input], outputs=final_model_output,
                    name='Final_output')

final_model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss='mse')

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath='best_weights.hdf5',
    save_best_only=True,
    save_weights_only=True,
    monitor='val_loss',
    mode='min',
    verbose=1
)

history = final_model.fit(
    [train_xd, train_xi], train_y,
    epochs=500,
    batch_size=train_y.shape[0],
    validation_data=([val_xd, val_xi], val_y),
    callbacks=[checkpoint],
    shuffle=False
)

pyplot.plot(history.history['loss'], label='train')
pyplot.plot(history.history['val_loss'], label='val')
pyplot.legend()
pyplot.show()
# ---------------------------------------------------------



# ---------------------------------------------------------
# Load best weights and continue with your OMA-weight logic
# Load best weights to the model
final_model.load_weights('best_weights.hdf5')
y_pred = final_model.predict([test_xd, test_xi])

# Get the neuron output in concat layer
concat_model = Model(inputs=final_model.input, outputs=final_model.get_layer('Concatenate').output)
concatenated_output = concat_model.predict([train_xd, train_xi])
print(concatenated_output.shape)  # (number of train-data, num of neuron)

data = concatenated_output
targets = train_y.values.reshape(-1)

def fitness(weights, data, targets):
    predictions = expit(np.dot(data, weights))  # sigmoid function applied
    error = np.mean((targets - predictions) ** 2.0)  # MSE
    return error

def objfun1(weights):
    return fitness(weights, data, targets)

def rangeCheck(x):
    for i in range(0, x.size):
        if x[i] < Lb1:
            x[i] = Lb1
        if x[i] > Ub1:
            x[i] = Ub1

nVar1 = concatenated_output.shape[1]
Ub1 = 1
Lb1 = -1
maxiter1 = 100
npop1 = 100


#1 Naked eye phase
x = np.zeros((npop1, nVar1))
fit = np.zeros((npop1, 1))
x[0, ] = np.random.rand(1, nVar1)
for i in range(1, npop1):
    x[i, ] = x[i - 1, ] * (1 - x[i - 1, ])

for i in range(0, npop1):
    x[i, ] = Lb1 + x[i, ] * (Ub1 - Lb1)
    fit[i, ] = objfun1(x[i, ])

#OMA Main Loop
for it in range(0, maxiter1):
    idx = np.argmin(fit)
    bestsol1 = x[idx, ]
    bestmag1 = fit[idx, ]
#     print("Iter {}: {}".format(it,bestmag1))
    for i in range(0, npop1):
        #2 Objective Lens Phase
        xnew = bestsol1 + np.random.rand(nVar1) * 1.4 * (x[i, ])
        rangeCheck(xnew)
        fitnew = objfun1(xnew)
        if fitnew < fit[i, ]:
            fit[i, ] = fitnew
            x[i, ] = xnew

        #3 Eyepiece phase
        j = r.randrange(0, npop1)
        while j == i:
            j = r.randrange(0, npop1)
        if fit[i, ] >= fit[j, ]:
            space = x[j, ] - x[i, ]
        else:
            space = x[i, ] - x[j, ]
        xnew = x[i, ] + np.random.rand(nVar1) * (0.55 * space)
        rangeCheck(xnew)
        fitnew = objfun1(xnew)
        if fitnew < fit[i, ]:
            fit[i, ] = fitnew
            x[i, ] = xnew

idx = np.argmin(fit)
bestsol1 = x[idx, ]
bestmag1 = fit[idx, ]
print(bestsol1)
print("Train_MSE:", bestmag1)

for i, weight in enumerate(bestsol1):
    print("W{} = {:.6f}".format(i + 1, weight))

sum_matrix = np.sum(bestsol1)
print("The sum of the weight:", sum_matrix)

# Predict using the testing dataset
y_out_concat = concat_model.predict([test_xd, test_xi])
y_pred_OMA = expit(np.dot(y_out_concat, bestsol1))
print(y_pred_OMA.shape)
# ---------------------------------------------------------



# ---------------------------------------------------------
# Denormalize Output
max_y = 1000  # target variable's maximum value from whole dataset
min_y = 20    # target variable's minimum value from whole dataset

test_y_act = test_y * (max_y - min_y) + min_y
test_y_act = test_y_act.values.reshape(-1)
y_pred_OMA_act = y_pred_OMA * (max_y - min_y) + min_y
y_pred_OMA_act = y_pred_OMA_act.reshape(-1)
y_pred_act = y_pred * (max_y - min_y) + min_y
y_pred_act = y_pred_act.reshape(-1)

# act means actual value, the denormalized value

# Evaluation Metrics (OMA-based prediction)
corr, _ = pearsonr(test_y_act, y_pred_OMA_act)
r2 = r2_score(test_y_act, y_pred_OMA_act)
mape = mean_absolute_percentage_error(test_y_act, y_pred_OMA_act)
mae = mean_absolute_error(test_y, y_pred_OMA)
mse = mean_squared_error(test_y, y_pred_OMA)
rmse = np.sqrt(mse)

# mae, mse, rmse are using normalized value, not actual. Therefore, the value will be in range of 0 and 1 for model comparison

print("R: %.4f" % corr)
print("R2: %.4f" % r2)
print("MSE: %.4f" % mse)
print('RMSE: %.4f' % rmse)
print('MAE: %.4f' % mae)
print('MAPE: %.4f' % mape)


# calculating RI
ri = (corr + r2 + (1 - rmse) + (1 - mape) + (1 - mae)) / 5
print("RI: %.4f" % ri)
# ---------------------------------------------------------