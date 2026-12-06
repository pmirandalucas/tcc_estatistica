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
import keras
from sklearn.preprocessing import OneHotEncoder
import sklearn.metrics as skm


def scaleCCC(x):
    """
    Histogram scaler
    """
    return (x - np.nanpercentile(x, 2))/(np.nanpercentile(x, 98) - np.nanpercentile(x, 2))

def for_another_time():
    """
    processing for another time(never)
    """

    imgg = pre_processing(img)
    img_g = rgb2gray(imgg)
    s = np.linspace(0, 2 * np.pi, 400)
    size_m = np.int16(img_g.shape[0]*0.5)
    r = size_m * (1 + np.sin(s))
    c = size_m * (1 + np.cos(s))
    init = np.array([r, c]).T
    contour = active_contour(
        gaussian(img_g, sigma=3, preserve_range=False),
        init,
        alpha=0.01,
        beta=10,
        gamma=0.001,
    )
    pass

def plot_img():
    """
    plot the image
    """

    fig, ax = plt.subplots(2, 3, figsize=(9.2,5.6),
                           sharex=True, sharey=True)

    with open("data/test_files.txt", "r") as arq:
        for ii in range(2):
            for jj in range(3):
                file = arq.readline().replace("\\", "/")
                print(file)
                leaf = file.split("/")[-2].replace("___", "_")
                img = imread(file[:-1])
                ax[ii,jj].imshow(img)
                ax[ii,jj].set_xticks([])
                ax[ii,jj].set_yticks([])
                ax[ii,jj].set_xlim((0,256))
                ax[ii,jj].set_ylim((0,256))
                ax[ii,jj].set_title(leaf, fontsize= 8)
    fig.savefig("./figures/plants_samples.pdf", dpi=400, bbox_inches='tight')
    # plt.show()
    pass


def pre_processing(y_data):
    """
    basically for one hot encoder
    """

    n_classes = np.unique(y_data).shape[0]
    encoder = OneHotEncoder(sparse_output=False).fit(y_data.reshape(-1,1))
    y_data_encoded = encoder.transform(y_data.reshape(-1,1))

    return y_data_encoded, encoder.categories_[0]

def create_pred():
    """
    Create the prediction data set
    """

    X_data_test, y_data_test = [], []
    with open("data/test_files.txt", "r") as arq:
        # for file in arq.readlines():
        for _ in range(5000):
            file = arq.readline()
            img = imread(file[:-1].replace("\\", "/"))
            # img = imread(file[:-1])
            if img.shape == (256,256,3):
                # yi = file.split('\\')[-2].split('___')
                yi = file.split('/')[-2].split('___')
                y_data_test.append(yi)
                X_data_test.append(img)
            else:
                print(file)
    y_data_test = np.array(y_data_test)
    X_data_test = np.array(X_data_test)
    X_data_test = X_data_test/255.

    print(y_data_test)
    y_test_full = np.array(["{}_{}".format(ii,jj) for ii,jj in y_data_test])
    _, classes_full = pre_processing(y_test_full)

    y_test, classes = pre_processing(y_data_test[:,0])

    # # load the models
    models_load = {}
    history = {}
    models_load['full'] = keras.saving.load_model("models/full.keras")
    history['full'] = np.load('models/full_history.npy', allow_pickle='TRUE').item()
    models_load['all'] = keras.saving.load_model("models/all.keras")
    history['all'] = np.load('models/all_history.npy', allow_pickle='TRUE').item()
    classes_ds = {}
    for lb in classes:
        models_load[lb] = keras.saving.load_model("models/{}.keras".format(lb))
        # history[lb] = np.load('models/{}_history.npy'.format(lb), allow_pickle='TRUE').item()
        _, classes_ds[lb] = pre_processing(y_data_test[y_data_test[:, 0] == lb, 1])

    # Prediction full model
    y_pred_full = np.argmax(models_load['full'].predict(X_data_test), axis=1)

    # Prediction in stages
    y_pred = np.argmax(models_load['all'].predict(X_data_test), axis=1)

    print(classes)
    y_pred_diseases = np.empty(y_pred.shape[0], dtype='int')
    for lp, lm in enumerate(classes):
        li = np.where(y_pred == lp)[0]
        y_pred_diseases[li] = np.argmax(models_load[lm].predict(X_data_test[li]), axis=1)
        print(lm, classes_ds[lm], np.unique(y_pred[li]), np.unique(y_pred_diseases[li]))

    # Save results
    leaf, leaf_ds = [], []
    for li in range(y_data_test.shape[0]):
        leaf.append(classes[y_pred[li]])
        leaf_ds.append(classes_ds[classes[y_pred[li]]][y_pred_diseases[li]])

    df = pd.DataFrame({
                "full":[classes_full[ii] for ii in y_pred_full],
                "leaf":leaf,
                "leaf_ds":leaf_ds,
                "real":y_test_full.tolist()
        })
    df.to_csv("data/results_full_batch_29072025.csv", sep=',')

    pass


def print_acc(y_true, y_pred_full, y_pred_new):
    acc_full = skm.accuracy_score(y_true, y_pred_full)
    acc_leaf = skm.accuracy_score(y_true, y_pred_new)
    print("ACC: {} - {}".format(acc_full, acc_leaf))

    f1_full = skm.f1_score(y_true, y_pred_full, average='weighted')
    f1_leaf = skm.f1_score(y_true, y_pred_new, average='weighted')
    print("F1: {} - {}".format(f1_full, f1_leaf))
    pass


def plot_confusion_matrix(y_true, y_pred, title):
    """
    Confusion matrix
    """

    # if title == 'full':
    #     figsize = (40,16)
    #     fontsize = 10
    # elif title == 'new':
    #     figsize = (40,16)
    #     fontsize = 10
    # figsize = (40,16)
    figsize = (20,8)
    fontsize = 10

    fig, ax = plt.subplots(figsize=figsize)

    labels_c = np.unique(y_true)
    labels_n = np.arange(1,labels_c.shape[0]+1)
    cm = skm.confusion_matrix(y_true, y_pred, labels=labels_c)
    disp = skm.ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels_n)
    disp.plot(cmap=plt.cm.Blues, colorbar=False, ax=ax)
    for labels in disp.text_.ravel():
        labels.set_fontsize(fontsize) 

    text_labels = "" 
    for li, ll in zip(labels_n, labels_c):
        text_labels += "{} - {}\n".format(li, ll)
    props = dict(boxstyle='round', facecolor='grey', alpha=0.15)  # bbox features
    ax.text(1.03, 0.98, text_labels, transform=ax.transAxes, fontsize=12, verticalalignment='top', bbox=props)
    fig.savefig("figures/confusion_matrix_{}.pdf".format(title), dpi=400, bbox_inches='tight')
    pass

def analyse_pred():
    df = pd.read_csv("data/results_full_batch_29072025.csv", sep=',')

    # separate leaf and diseases
    full_list = np.array([fi.replace(",_", "").split("_", 1) for fi in df['full']])
    real_list = np.array([fi.replace(",_", "").split("_", 1) for fi in df['real']])

    df['full_leaf'] = full_list[:,0]
    df['full_ds'] = full_list[:,1]
    df['real_leaf'] = real_list[:,0]
    df['real_ds'] = real_list[:,1]
    df['leaf'] = df['leaf'].str.replace(",_","")
    df['real'] = df['real'].str.replace(",_","")
    df['full'] = df['full'].str.replace(",_","")

    # conc leaf and ds for new model
    df['conc_leaf_ds'] = ["{}_{}".format(ll,ld) for ll, ld in zip(df['leaf'], df['leaf_ds'])]

    # # Full modes
    # print_acc(df['real'], df['full'], df['conc_leaf_ds'])
    # plot_confusion_matrix(df['real'], df['full'], "full")
    # plot_confusion_matrix(df['real'], df['conc_leaf_ds'], "new")

    # Leaf models
    print_acc(df['real_leaf'], df['full_leaf'], df['leaf'])
    plot_confusion_matrix(df['real_leaf'], df['full_leaf'], "full_leaf")
    plot_confusion_matrix(df['real_leaf'], df['leaf'], "new_leaf")

    pass

def plot_history():
    """
    plot the accuracy and loss during the learning process
    """
    # history = {}
    # history['full'] = np.load('models/full_history.npy', allow_pickle='TRUE').item()
    # history['all'] = np.load('models/all_history.npy', allow_pickle='TRUE').item()

    fig, ax = plt.subplots()
    hh = np.load('models/full_history.npy', allow_pickle='TRUE').item()
    epochs = np.arange(10)
    keys = ['accuracy', 'loss']
    for key in keys:
        ax.plot(epochs, hh[key], label="Model 1-{}".format(key))
    hh = np.load('models/all_history.npy', allow_pickle='TRUE').item()
    for key in keys:
        ax.plot(epochs, hh[key], label="Model 1-{}".format(key))
    ax.legend()
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Valor")
    ax.grid()
    fig.savefig("figures/training_history.pdf", dpi=400, bbox_inches='tight')

    pass


if __name__ == '__main__':
    """
    Main analysis
    """

    # plot_img()
    # create_pred()
    # analyse_pred()
