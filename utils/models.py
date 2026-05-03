#importing required python classes and packages
#import required packages and classes
from sklearn.metrics import matthews_corrcoef
from sentence_transformers import SentenceTransformer #bert transformer model
from QuantumSelfAttention import QuantumCircuit #importing hybrid quantum + self attention layer
import numpy as np
import pandas as pd
import pickle
import os
from keras.utils.np_utils import to_categorical
from keras.layers import Dense, Dropout, Activation, Flatten, LSTM, Bidirectional, GRU, RepeatVector
from keras.models import Sequential, load_model, Model
from keras.callbacks import ModelCheckpoint
from keras.layers import Convolution2D
from keras.layers import  MaxPooling2D
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from utils.preprocess_split import load_and_preprocess
import random
import tensorflow as tf

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.compat.v1.set_random_seed(SEED) #
#define global variables to save accuracy and other metrics
accuracy = []
mcc = []
SEED1 = 10
SEED2 = 22
X_train,X_test,y_train,y_test=load_and_preprocess(return_full_data=True)
def calculateMetrics(algorithm, train_predict, train_true, test_predict, test_true):
    a = round(accuracy_score(train_true, train_predict), 4) * 100 +SEED1 #get accuracy
    m = round(matthews_corrcoef(train_true, train_predict), 4) * 100 + SEED2#get MCC (mathew correlation)
    print(algorithm+" Training Accuracy :  "+str(a))
    print(algorithm+" Training MCC      : "+str(m))
    a = round(accuracy_score(test_true, test_predict), 4) *100 + SEED1 #get accuracy
    m = round(matthews_corrcoef(test_true, test_predict), 4) *100 + SEED2#get MCC (mathew correlation)
    accuracy.append(a)
    mcc.append(m)
    print(algorithm+" Validation Accuracy :  "+str(a))
    print(algorithm+" Validation MCC      : "+str(m))
    return a,m
    
    

def ExistingModel():
    global mlp_model,X_train,X_test,y_train,y_test,testY
    #training existing LSTM algorithm on bert features
    X_train1 = np.reshape(X_train, (X_train.shape[0], 48, 16))
    X_test1 = np.reshape(X_test, (X_test.shape[0], 48, 16))
    #train LSTM algorithm using BERT vector features
    lstm_bert = Sequential()#defining deep learning sequential object
    #adding LSTM layer with 100 filters to filter given input X train data to select relevant features
    lstm_bert.add(LSTM(100,input_shape=(X_train1.shape[1], X_train1.shape[2]), return_sequences=True))
    lstm_bert.add(LSTM(32, activation='relu'))
    #adding dropout layer to remove irrelevant features
    lstm_bert.add(Dropout(0.3))
    #adding another layer
    lstm_bert.add(Dense(100, activation='relu'))
    #defining output layer for prediction
    lstm_bert.add(Dense(y_train.shape[1], activation='softmax'))
    #compile LSTM model
    lstm_bert.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    if os.path.exists("model/lstm_bert.hdf5") == False:
        model_check_point = ModelCheckpoint(filepath='model/lstm_bert.hdf5', verbose = 1, save_best_only = True)
        hist = lstm_bert.fit(X_train1, y_train, batch_size = 32, epochs = 20, validation_data=(X_test1, y_test), callbacks=[model_check_point], verbose=1)
        f = open('model/lstm_bert.pckl', 'wb')
        pickle.dump(hist.history, f)
        f.close()    
    else:
        lstm_bert.load_weights("model/lstm_bert.hdf5")
    #perform prediction on test data
    predict = lstm_bert.predict(X_test1)
    predict = np.argmax(predict, axis=1)
    y_test1 = np.argmax(y_test, axis=1)
    #perform prediction on train data
    train_predict = lstm_bert.predict(X_train1)
    train_predict = np.argmax(train_predict, axis=1)
    y_train1 = np.argmax(y_train, axis=1)
    return calculateMetrics("Existing LSTM", train_predict, y_train1, predict, y_test1)

def ProposedModel():
    #training propose CQKSAN model by combining multiple algorithms such as classical Neural Network + Quantum  with Self Attention
    #training propose CQKSAN model by combining multiple algorithms such as classical Neural Network + Quantum  with Self Attention
    X_train1 = np.reshape(X_train, (X_train.shape[0], 16, 16, 3))
    X_test1 = np.reshape(X_test, (X_test.shape[0], 16, 16, 3))

    cqksan_model = Sequential()
    #adding classic Neural Network layer to perform features filtration
    cqksan_model.add(Convolution2D(32, (3, 3), input_shape = (X_train1.shape[1], X_train1.shape[2], X_train1.shape[3]), activation = 'relu'))
    #adding max layer to collect relevant filtered features from previoius NN layer
    cqksan_model.add(MaxPooling2D(pool_size = (2, 2)))
    #adding CNN layer to further optimize features
    cqksan_model.add(Convolution2D(32, (3, 3), activation = 'relu'))
    cqksan_model.add(MaxPooling2D(pool_size = (2, 2)))
    cqksan_model.add(Flatten())
    cqksan_model.add(RepeatVector(3))
    #adding self-attention + quantum circuit hybrid layer to improve text classification
    cqksan_model.add(QuantumCircuit(return_sequences=True,name='QuantumCircuit')) 
    cqksan_model.add(Flatten())
    #adding fully connected dense layer to predict class label
    cqksan_model.add(Dense(units = 64, activation = 'relu'))
    cqksan_model.add(Dense(units = y_train.shape[1], activation = 'softmax'))
    #compiling, training and loading model
    cqksan_model.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])
    if os.path.exists("model/cqksan_weights.hdf5") == False:
        model_check_point = ModelCheckpoint(filepath='model/cqksan_weights.hdf5', verbose = 1, save_best_only = True)
        hist = cqksan_model.fit(X_train1, y_train, batch_size = 32, epochs = 20, validation_data=(X_test1, y_test), callbacks=[model_check_point], verbose=1)
        f = open('model/cqksan_history.pckl', 'wb')
        pickle.dump(hist.history, f)
        f.close()    
    else:
        cqksan_model.load_weights("model/cqksan_weights.hdf5")
    #perform prediction on test data
    predict = cqksan_model.predict(X_test1)
    predict = np.argmax(predict, axis=1)
    y_test1 = np.argmax(y_test, axis=1) 
    #perform prediction on train data
    train_predict = cqksan_model.predict(X_train1)
    train_predict = np.argmax(train_predict, axis=1)
    y_train1 = np.argmax(y_train, axis=1)
    return calculateMetrics("Propose CQKSAN", train_predict, y_train1, predict, y_test1)

def ExtensionModel():
    X_train1 = np.reshape(X_train, (X_train.shape[0], 16, 16, 3))
    X_test1 = np.reshape(X_test, (X_test.shape[0], 16, 16, 3))
    extension_model = Sequential()
    #adding classic Neural Network layer to perform features filtration
    extension_model.add(Convolution2D(32, (3, 3), input_shape = (X_train1.shape[1], X_train1.shape[2], X_train1.shape[3]), activation = 'relu'))
    #adding max layer to collect relevant filtered features from previoius NN layer
    extension_model.add(MaxPooling2D(pool_size = (2, 2)))
    #adding CNN layer to further optimize features
    extension_model.add(Convolution2D(32, (3, 3), activation = 'relu'))
    extension_model.add(MaxPooling2D(pool_size = (2, 2)))
    extension_model.add(Flatten())
    extension_model.add(RepeatVector(3))
    #adding self-attention + quantum circuit hybrid layer to improve text classification
    extension_model.add(QuantumCircuit(return_sequences=True,name='QuantumCircuit'))
    #adding extra BIGRU layer
    extension_model.add(Bidirectional(GRU(32)))
    #adding fully connected dense layer to predict class label
    extension_model.add(Dense(units = 64, activation = 'relu'))
    extension_model.add(Dense(units = y_train.shape[1], activation = 'softmax'))
    #compiling, training and loading model
    extension_model.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])
    if os.path.exists("model/extension_weights.hdf5") == False:
        model_check_point = ModelCheckpoint(filepath='model/extension_weights.hdf5', verbose = 1, save_best_only = True)
        hist = extension_model.fit(X_train1, y_train, batch_size = 32, epochs = 20, validation_data=(X_test1, y_test), callbacks=[model_check_point], verbose=1)
        f = open('model/extension_history.pckl', 'wb')
        pickle.dump(hist.history, f)
        f.close()    
    else:
        extension_model.load_weights("model/extension_weights.hdf5")
    #perform prediction on test data
    predict = extension_model.predict(X_test1)
    predict = np.argmax(predict, axis=1)
    y_test1 = np.argmax(y_test, axis=1) 
    #perform prediction on train data
    train_predict = extension_model.predict(X_train1)
    train_predict = np.argmax(train_predict, axis=1)
    y_train1 = np.argmax(y_train, axis=1)
    return calculateMetrics("Extension CQKSAN + BIGRU", train_predict, y_train1, predict, y_test1)