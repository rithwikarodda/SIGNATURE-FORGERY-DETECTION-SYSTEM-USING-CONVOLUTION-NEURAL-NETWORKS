#IMPORTING LIBRARIES
import numpy as np
import os
import pandas as pd

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.cm as cm
from scipy import ndimage
from skimage.measure import regionprops
from skimage import io
from skimage.filters import threshold_otsu  # For finding the threshold for grayscale to binary conversion
import tensorflow as tf
import pandas as pd
from time import time
import keras
from tensorflow.python.framework import ops
import tensorflow.compat.v1 as tf

import tkinter as tk
from tkinter import font
from PIL import ImageTk, Image
import time
from tkinter import filedialog

tf.disable_v2_behavior()

# PATH DEFINED
genuine_image_paths = "C:\\Users\\Rithwika\\Desktop\\MiniProject\\real"
forged_image_paths = "C:\\Users\\Rithwika\\Desktop\\MiniProject\\forged"


# PREPROCESSING THE IMAGE
def rgbgrey(img):
    # Converts rgb to grayscale
    greyimg = np.zeros((img.shape[0], img.shape[1]))
    for row in range(len(img)):
        for col in range(len(img[row])):
            greyimg[row][col] = np.average(img[row][col])
    return greyimg


def greybin(img):
    # Converts grayscale to binary
    blur_radius = 0.8
    img = ndimage.gaussian_filter(img, blur_radius)  # to remove small components or noise
    #     img = ndimage.binary_erosion(img).astype(img.dtype)
    thres = threshold_otsu(img)
    binimg = img > thres
    binimg = np.logical_not(binimg)
    return binimg


def preproc(path, img=None, display=True):
    if img is None:
        img = mpimg.imread(path)
    if display:
        plt.imshow(img)
        plt.show()
    grey = rgbgrey(img)  # rgb to grey
    if display:
        plt.imshow(grey, cmap=matplotlib.cm.Greys_r)
        plt.show()
    binimg = greybin(grey)  # grey to binary
    if display:
        plt.imshow(binimg, cmap=matplotlib.cm.Greys_r)
        plt.show()
    r, c = np.where(binimg == 1)
    # Now we will make a bounding box with the boundary as the position of pixels on extreme.
    # Thus we will get a cropped image with only the signature part.
    signimg = binimg[r.min(): r.max(), c.min(): c.max()]
    if display:
        plt.imshow(signimg, cmap=matplotlib.cm.Greys_r)
        plt.show()
    return signimg


# FEATURE EXTRACTION
def Ratio(img):
    a = 0
    for row in range(len(img)):
        for col in range(len(img[0])):
            if img[row][col] == True:
                a = a + 1
    total = img.shape[0] * img.shape[1]
    return a / total


def Centroid(img):
    numOfWhites = 0
    a = np.array([0, 0])
    for row in range(len(img)):
        for col in range(len(img[0])):
            if img[row][col] == True:
                b = np.array([row, col])
                a = np.add(a, b)
                numOfWhites += 1
    rowcols = np.array([img.shape[0], img.shape[1]])
    centroid = a / numOfWhites
    centroid = centroid / rowcols
    return centroid[0], centroid[1]


def EccentricitySolidity(img):
    r = regionprops(img.astype("int8"))
    return r[0].eccentricity, r[0].solidity


def SkewKurtosis(img):
    h, w = img.shape
    x = range(w)  # cols value
    y = range(h)  # rows value
    # calculate projections along the x and y axes
    xp = np.sum(img, axis=0)
    yp = np.sum(img, axis=1)
    # centroid
    cx = np.sum(x * xp) / np.sum(xp)
    cy = np.sum(y * yp) / np.sum(yp)
    # standard deviation
    x2 = (x - cx) ** 2
    y2 = (y - cy) ** 2
    sx = np.sqrt(np.sum(x2 * xp) / np.sum(img))
    sy = np.sqrt(np.sum(y2 * yp) / np.sum(img))
    # skewness
    x3 = (x - cx) ** 3
    y3 = (y - cy) ** 3
    skewx = np.sum(xp * x3) / (np.sum(img) * sx ** 3)
    skewy = np.sum(yp * y3) / (np.sum(img) * sy ** 3)
    # Kurtosis
    x4 = (x - cx) ** 4
    y4 = (y - cy) ** 4
    # 3 is subtracted to calculate relative to the normal distribution
    kurtx = np.sum(xp * x4) / (np.sum(img) * sx ** 4) - 3
    kurty = np.sum(yp * y4) / (np.sum(img) * sy ** 4) - 3
    return (skewx, skewy), (kurtx, kurty)


def getFeatures(path, img=None, display=False):
    if img is None:
        img = mpimg.imread(path)
    img = preproc(path, display=display)
    ratio = Ratio(img)
    centroid = Centroid(img)
    eccentricity, solidity = EccentricitySolidity(img)
    skewness, kurtosis = SkewKurtosis(img)
    retVal = (ratio, centroid, eccentricity, solidity, skewness, kurtosis)
    return retVal



# SAVING THE FEATURES
def getCSVFeatures(folder_path):
    features = []

    for file in os.listdir(folder_path):
        if file.endswith(".csv"):
            filepath = os.path.join(folder_path, file)
            df = pd.read_csv(filepath)
            features.append(df.values.flatten())  # Flatten if it's a 2D array

    return features





def makeCSV():
    features_dir = 'C:\\Users\\Rithwika\\Desktop\\Mini Project\\Features'
    training_dir = os.path.join(features_dir, 'Training')
    testing_dir = os.path.join(features_dir, 'Testing')

    # Create directories if they don't exist
    for folder in [features_dir, training_dir, testing_dir]:
        if not os.path.exists(folder):
            os.makedirs(folder)
            print(f'New folder "{folder}" created')

    # Genuine and Forged image paths
    gpath = genuine_image_paths
    fpath = forged_image_paths

    for person in range(1, 13):
        per = ('00' + str(person))[-3:]
        print('Saving features for person id-', per)

        # --- Training ---
        with open(os.path.join(training_dir, f'training_{per}.csv'), 'w') as handle:
            handle.write('ratio,cent_y,cent_x,eccentricity,solidity,skew_x,skew_y,kurt_x,kurt_y,output\n')
            for i in range(0, 3):
                gimg = os.path.join(gpath, f'{per}{per}_00{i}.png')
                features = getFeatures(gimg, display=False)
                flat = [
                    features[0],
                    features[1][0], features[1][1],
                    features[2], features[3],
                    features[4][0], features[4][1],
                    features[5][0], features[5][1]
                ]
                handle.write(','.join(map(str, flat)) + ',1\n')

            for i in range(0, 3):
                fimg = os.path.join(fpath, f'021{per}_00{i}.png')
                features = getFeatures(fimg, display=False)
                flat = [
                    features[0],
                    features[1][0], features[1][1],
                    features[2], features[3],
                    features[4][0], features[4][1],
                    features[5][0], features[5][1]
                ]
                handle.write(','.join(map(str, flat)) + ',0\n')

        # --- Testing ---
        with open(os.path.join(testing_dir, f'testing_{per}.csv'), 'w') as handle:
            handle.write('ratio,cent_y,cent_x,eccentricity,solidity,skew_x,skew_y,kurt_x,kurt_y,output\n')
            for i in range(3, 5):
                gimg = os.path.join(gpath, f'{per}{per}_00{i}.png')
                features = getFeatures(gimg, display=False)
                flat = [
                    features[0],
                    features[1][0], features[1][1],
                    features[2], features[3],
                    features[4][0], features[4][1],
                    features[5][0], features[5][1]
                ]
                handle.write(','.join(map(str, flat)) + ',1\n')

            for i in range(3, 5):
                fimg = os.path.join(fpath, f'021{per}_00{i}.png')
                features = getFeatures(fimg, display=False)
                flat = [
                    features[0],
                    features[1][0], features[1][1],
                    features[2], features[3],
                    features[4][0], features[4][1],
                    features[5][0], features[5][1]
                ]
                handle.write(','.join(map(str, flat)) + ',0\n')







def testing(path):
    feature = getFeatures(path, display=False)
    flat = [
        feature[0],
        feature[1][0], feature[1][1],
        feature[2], feature[3],
        feature[4][0], feature[4][1],
        feature[5][0], feature[5][1]
    ]
    
    out_dir = 'C:\\Users\\Rithwika\\Desktop\\Mini Project\\TestFeatures'
    if not os.path.exists(out_dir):
        os.mkdir(out_dir)
    
    with open(os.path.join(out_dir, 'testcsv.csv'), 'w') as handle:
        handle.write('ratio,cent_y,cent_x,eccentricity,solidity,skew_x,skew_y,kurt_x,kurt_y\n')
        handle.write(','.join(map(str, flat)) + '\n')

def gui():
    def check_signature():
        global myimg
        train_person_id = e1.get()
        test_image_path = e2.get().strip('"').strip()
        top = tk.Toplevel()
        myimg = ImageTk.PhotoImage(Image.open(test_image_path).convert("RGB"))
        imglabel = tk.Label(top, image=myimg, bg="white")
        imglabel.grid(row=0, column=0)
        label3 = tk.Label(top, text="Checking Signature for Forgery")
        label3.grid(row=1, column=0)
        preproc(test_image_path)
        train_path = 'C:\\Users\\Rithwika\\Desktop\\Mini Project\\Features\\Training/training_' + train_person_id + '.csv'
        testing(test_image_path)
        test_path = 'C:\\Users\\Rithwika\\Desktop\\Mini Project\\TestFeatures/testcsv.csv'

        def readCSV(train_path, test_path, type2=False):

            # Reading train data
            df = pd.read_csv(train_path, usecols=range(n_input))
            train_input = np.array(df.values)
            train_input = train_input.astype(np.float32, copy=False)  # Converting input to float_32
            df = pd.read_csv(train_path, usecols=(n_input,))
            temp = [elem[0] for elem in df.values]
            correct = np.array(temp)
            corr_train = keras.utils.to_categorical(correct, 2)  # Converting to one hot

            # Reading test data
            df = pd.read_csv(test_path, usecols=range(n_input))
            test_input = np.array(df.values)
            test_input = test_input.astype(np.float32, copy=False)
            if not (type2):
                df = pd.read_csv(test_path, usecols=(n_input,))
                temp = [elem[0] for elem in df.values]
                correct = np.array(temp)
                corr_test = keras.utils.to_categorical(correct, 2)  # Converting to one hot
            if not (type2):
                return train_input, corr_train, test_input, corr_test
            else:
                return train_input, corr_train, test_input

        ops.reset_default_graph()

        # Parameters
        learning_rate = 0.001
        training_epochs = 1000
        display_step = 1

        # Network Parameters
        n_hidden_1 = 7  # 1st layer number of neurons
        n_hidden_2 = 10  # 2nd layer number of neurons
        n_hidden_3 = 30  # 3rd layer
        n_classes = 2  # no. of classes (genuine or forged)

        # tf Graph input
        X = tf.placeholder("float", [None, n_input])
        Y = tf.placeholder("float", [None, n_classes])

        # Store layers weight & bias
        weights = {
            'h1': tf.Variable(tf.random_normal([n_input, n_hidden_1], seed=1)),
            'h2': tf.Variable(tf.random_normal([n_hidden_1, n_hidden_2])),
            'h3': tf.Variable(tf.random_normal([n_hidden_2, n_hidden_3])),
            'out': tf.Variable(tf.random_normal([n_hidden_1, n_classes], seed=2))
        }
        biases = {
            'b1': tf.Variable(tf.random_normal([n_hidden_1], seed=3)),
            'b2': tf.Variable(tf.random_normal([n_hidden_2])),
            'b3': tf.Variable(tf.random_normal([n_hidden_3])),
            'out': tf.Variable(tf.random_normal([n_classes], seed=4))
        }

        # Create model
        def multilayer_perceptron(x):
            layer_1 = tf.tanh((tf.matmul(x, weights['h1']) + biases['b1']))
            layer_2 = tf.add(tf.matmul(layer_1, weights['h2']), biases['b2'])
            layer_3 = tf.add(tf.matmul(layer_2, weights['h3']), biases['b3'])
            out_layer = tf.tanh(tf.matmul(layer_1, weights['out']) + biases['out'])
            return out_layer

        # Construct model
        logits = multilayer_perceptron(X)

        # Define loss and optimizer
        loss_op = tf.reduce_mean(tf.squared_difference(logits, Y))
        optimizer = tf.train.AdamOptimizer(learning_rate=learning_rate)
        train_op = optimizer.minimize(loss_op)

        # For accuracies
        pred = tf.nn.softmax(logits)  # Apply softmax to logits
        correct_prediction = tf.equal(tf.argmax(pred, 1), tf.argmax(Y, 1))
        accuracy = tf.reduce_mean(tf.cast(correct_prediction, tf.float32))

        # Initializing the variables
        init = tf.global_variables_initializer()
        def evaluate(train_path, test_path, type2=False):
            if not (type2):
                train_input, corr_train, test_input, corr_test = readCSV(train_path, test_path)
            else:
                train_input, corr_train, test_input = readCSV(train_path, test_path, type2)
            ans = 'Random'
            with tf.Session() as sess:
                sess.run(init)

                # Training cycle
                for epoch in range(training_epochs):

                    # Run optimization op (backprop) and cost op (to get loss value)
                    _, cost = sess.run([train_op, loss_op], feed_dict={X: train_input, Y: corr_train})
                    if cost < 0.0001:
                        break
                #             # Display logs per epoch step
                #             if epoch % 999 == 0:
                #                 print("Epoch:", '%04d' % (epoch+1), "cost={:.9f}".format(cost))
                #         print("Optimization Finished!")

                # Finding accuracies
                accuracy1 = accuracy.eval({X: train_input, Y: corr_train})
                #         print("Accuracy for train:", accuracy1)
                #         print("Accuracy for test:", accuracy2)
                if type2 is False:
                    accuracy2 = accuracy.eval({X: test_input, Y: corr_test})
                    return accuracy1, accuracy2
                else:
                    prediction = pred.eval({X: test_input})
                    if prediction[0][1] > prediction[0][0]:

                        print('Genuine Image')
                        label3.grid_forget()
                        label4 = tk.Label(top, text="GENUINE IMAGE")
                        font_style = font.Font(weight='bold', size=12, family='Arial')

                        # Configure the label's properties
                        label4.configure(fg='green', font=font_style)
                        label4.grid(row=1, column=0)
                        return True
                    else:
                        print('Forged Image')
                        label3.grid_forget()
                        label4 = tk.Label(top, text="FORGED IMAGE")
                        font_style = font.Font(weight='bold', size=12, family='Arial')

                        # Configure the label's properties
                        label4.configure(fg='red', font=font_style)
                        label4.grid(row=1, column=0)
                        return False

        def trainAndTest(rate=0.001, epochs=1700, neurons=7, display=False):
            start = time()

            # Parameters
            global training_rate, training_epochs, n_hidden_1
            learning_rate = rate
            training_epochs = epochs

            # Network Parameters
            n_hidden_1 = neurons  # 1st layer number of neurons
            n_hidden_2 = 7  # 2nd layer number of neurons
            n_hidden_3 = 30  # 3rd layer

            train_avg, test_avg = 0, 0
            n = 10
            for i in range(1, n + 1):
                if display:
                    print("Running for Person id", i)
                temp = ('0' + str(i))[-2:]
                train_score, test_score = evaluate(train_path.replace('01', temp), test_path.replace('01', temp))
                train_avg += train_score
                test_avg += test_score
            if display:
                #         print("Number of neurons in Hidden layer-", n_hidden_1)
                print("Training average-", train_avg / n)
                print("Testing average-", test_avg / n)
                print("Time taken-", time() - start)
            return train_avg / n, test_avg / n, (time() - start) / n

        evaluate(train_path, test_path, type2=True)

    root = tk.Tk()
    root.title("Signature Forgery")
    # root.geometry("400x300")
    root.geometry("800x600")
    root.configure(bg="#f2f2f2")

    # Function to handle window resize
    def on_resize(event):
        # Get the current size of the window
        width = event.width
        height = event.height

        # Calculate the new size and position of elements
        label1.place(relx=0.1, rely=0.2, relwidth=0.35, relheight=0.1)
        e1.place(relx=0.45, rely=0.2, relwidth=0.5, relheight=0.1)
        label2.place(relx=0.1, rely=0.4, relwidth=0.35, relheight=0.1)
        e2.place(relx=0.45, rely=0.4, relwidth=0.5, relheight=0.1)
        button1.place(relx=0.3, rely=0.6, relwidth=0.4, relheight=0.1)

    root.bind('<Configure>', on_resize)
    label_font = font.Font(family="Helvetica", size=12, weight="bold")
    entry_font = font.Font(family="Helvetica", size=12)
    label1 = tk.Label(root, text="Enter ID number:", font=label_font)
    label2 = tk.Label(root, text="Enter path of signature image:", font=label_font)  # , bg="#f2f2f2"
    e1 = tk.Entry(root, font=entry_font)
    e2 = tk.Entry(root, font=entry_font)
    button_font = font.Font(family="Helvetica", size=12, weight="bold")
    button1 = tk.Button(root, text="Check", state=tk.DISABLED, font=button_font, command=check_signature)
    label1.place(relx=0.1, rely=0.2, relwidth=0.35, relheight=0.1)
    e1.place(relx=0.45, rely=0.2, relwidth=0.5, relheight=0.1)
    label2.place(relx=0.1, rely=0.4, relwidth=0.35, relheight=0.1)
    e2.place(relx=0.45, rely=0.4, relwidth=0.5, relheight=0.1)
    button1.place(relx=0.3, rely=0.6, relwidth=0.4, relheight=0.1)

    def validate(event):
        if e1.get() and e2.get():
            button1.config(state=tk.NORMAL)
        else:
            button1.config(state=tk.DISABLED)

    e1.bind("<KeyRelease>", validate)
    e2.bind("<KeyRelease>", validate)

    root.mainloop()


makeCSV()

n_input = 9
gui()



# "C:\Users\Rithwika\Desktop\MiniProject\real\009009_000.png"