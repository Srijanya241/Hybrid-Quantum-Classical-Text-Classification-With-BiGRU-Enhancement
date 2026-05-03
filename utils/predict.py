from flask import jsonify
from sklearn.metrics import matthews_corrcoef
from sentence_transformers import SentenceTransformer
from QuantumSelfAttention import QuantumCircuit
import numpy as np
import pandas as pd
import pickle
import os
from keras.utils.np_utils import to_categorical
from keras.layers import Dense, Dropout, Activation, Flatten, LSTM, Bidirectional, GRU, RepeatVector
from keras.models import Sequential, load_model, Model
from keras.callbacks import ModelCheckpoint
from keras.layers import Convolution2D, MaxPooling2D
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

bert_model = SentenceTransformer('sentence-transformers/bert-base-nli-mean-tokens')

data = np.load("model/data.npy", allow_pickle=True)
X_train, X_test, y_train, y_test = data
X_train1 = np.reshape(X_train, (X_train.shape[0], 16, 16, 3))
X_test1 = np.reshape(X_test, (X_test.shape[0], 16, 16, 3))
labels = ['Positive', 'Negative']
# --------------------------------
# -------- MODEL LOADER ----------
# --------------------------------
def getModel():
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
    extension_model.load_weights("model/extension_weights.hdf5")
    return extension_model


# ----------------------------------------
# -------- JSON PREDICTION RETURN --------
# ----------------------------------------
def result(file_path):
    try:
        print("Loading test data from:", file_path)

        testData = pd.read_csv(file_path)
        if testData.shape[0] == 0:
            raise ValueError("CSV file is empty")

        # Load model
        extension_model = getModel()

        # reviews column name must match
        if 'Review' not in testData.columns:
            raise ValueError("CSV must contain a column named 'Review'")

        reviews = testData['Review'].astype(str).tolist()

        # Encode using BERT
        vector = bert_model.encode(reviews, convert_to_numpy=True)

        # reshape for model
        vector = np.reshape(vector, (vector.shape[0], 16, 16, 3))

        # prediction
        predictions = extension_model.predict(vector)
        predictions = np.argmax(predictions, axis=1)

        # Build JSON result
        results = []
        for i in range(len(predictions)):
            results.append({
                "index": i + 1,
                "review": reviews[i],
                "predicted": labels[predictions[i]]
            })

        return results

    except Exception as e:
        print("🔥 ERROR OCCURRED:", e)
        return {"error": str(e)}
