import numpy as np
import matplotlib.pyplot as plt
from matplotlib.image import imread
import pandas as pd
import glob
from skimage.filters import gaussian
from skimage.segmentation import (
    active_contour,
)
from skimage.restoration import rolling_ball
from skimage.color import rgb2gray
from sklearn.preprocessing import StandardScaler
import keras
from sklearn.preprocessing import OneHotEncoder, LabelEncoder

scaler = StandardScaler()
    
def create_data():
    """
    create the data sets
    """
    X_data = []
    y_data = []
    file_data = []
    for ii in glob.glob('./data/PlantVillage/train/*'):
        print(ii)
        for ci, jj in enumerate(glob.glob("{}/*".format(ii))):
            if ii == './data/PlantVillage/train/Background_without_leaves':
                continue
            else:
                # if ci % 10 == 0:
                # yi = ii.split('/')[-1].split('___')
                img = imread(jj)
                if img.shape == (256,256,3):
                    yi = ii.split('\\')[-1].split('___')
                    y_data.append(yi)
                    X_data.append(img)
                    file_data.append(jj)
                else:
                    print(jj)
    y_data = np.array(y_data)
    X_data = np.array(X_data)
    X_data = X_data/255.
    return X_data, y_data, file_data


def pre_processing(y_data):
    """
    basically for one hot encoder
    """

    n_classes = np.unique(y_data).shape[0]
    encoder = OneHotEncoder(sparse_output=False).fit(y_data.reshape(-1,1))
    y_data_encoded = encoder.transform(y_data.reshape(-1,1))

    return y_data_encoded, encoder.categories_[0]



def make_model(input_shape, num_classes):
    """
    Create model
    - https://keras.io/examples/vision/image_classification_from_scratch/
    - https://www.tensorflow.org/tutorials/images/cnn
    """
    model = keras.models.Sequential()
    model.add(keras.layers.Conv2D(32, (5, 5), activation='relu', input_shape=input_shape))
    model.add(keras.layers.MaxPooling2D((2, 2)))
    model.add(keras.layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(keras.layers.MaxPooling2D((2, 2)))
    model.add(keras.layers.Conv2D(128, (3, 3), activation='relu'))
    model.add(keras.layers.MaxPooling2D((2, 2)))
    model.add(keras.layers.Dropout(0.25))
    model.add(keras.layers.Flatten())
    model.add(keras.layers.Dense(1028, activation='relu'))
    model.add(keras.layers.Dense(num_classes))
    return model

def create_models(X_train, y_train):

    n_classes = y_train.shape[1]
    print(n_classes)
    model = make_model(input_shape=(X_train.shape[1], X_train.shape[2], 3,), num_classes=n_classes)
    # keras.utils.plot_model(model, show_shapes=True)

    model.compile(
        optimizer='adam',
        loss=keras.losses.CategoricalCrossentropy(from_logits=True),
        metrics=['accuracy'],
    )

    epochs = 10
    print(X_train.shape, y_train.shape)
    history = model.fit(
        x=X_train,
        y=y_train,
        epochs=epochs,
        validation_split=0.2
    )

    return model, history

def run_models(X_data, y_data, ri_train):
    """
    Generate and save the modes
    """

    X_train = X_data[ri_train]

    # Full model (nohealthy/disease separation)
    # y_temp = np.array(["{}_{}".format(ii,jj) for ii,jj in zip(y_data[:,0], y_data[:,1])])
    # y_encode, classes = pre_processing(y_temp)
    # y_train = y_encode[ri_train]

    # models_gen = {}
    # models_gen['full'], history = create_models(X_train, y_train)
    # models_gen['full'].save("models/full.keras")
    # np.save('models/full_history.npy',history.history)

    # # Model for the healthy data
    # y_encode, classes = pre_processing(y_data[:,0])
    # y_train = y_encode[ri_train]

    # models_gen['all'], history = create_models(X_train, y_train)
    # models_gen['all'].save("models/all.keras")
    # np.save('models/all_history.npy',history.history)

    y_temp = y_data[ri_train]
    # for lb in np.unique(y_data[ri, 0]):
    #     y_train, classes = pre_processing(y_temp[y_temp[:,0] == lb, 1])
    #     print(lb, y_train.shape)
    #     models_gen[lb], history = create_models(X_train[y_temp[:,0] == lb],
    #                                             y_train)
    #     models_gen[lb].save("models/{}.keras".format(lb))
    #     np.save('models/{}_history.npy'.format(lb), history.history)
    models_gen = {}
    lb = 'Tomato'
    y_temp = y_data[ri_train]
    y_train, classes = pre_processing(y_temp[y_temp[:,0] == lb, 1])
    print(lb, y_train.shape)
    models_gen[lb], history = create_models(X_train[y_temp[:,0] == lb],
                                            y_train)
    models_gen[lb].save("models/{}.keras".format(lb))
    np.save('models/{}_history.npy'.format(lb), history.history)
    pass


if __name__ == '__main__':

    np.random.seed(3333)
    

    X_data_all, y_data_all, file_data_all = create_data()

    split = 0.75
    ri = np.random.permutation(X_data_all.shape[0])
    ri_train = ri[:np.int16(split*X_data_all.shape[0])]
    ri_test = ri[np.int16(split*X_data_all.shape[0]):]

    # save test files
    with open("data/test_files.txt","w") as arq:
        for rr in ri_test:
            arq.write("{}\n".format(file_data_all[rr]))


    run_models(X_data_all, y_data_all, ri_train)

