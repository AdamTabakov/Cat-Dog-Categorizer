import cv2
import numpy as np
import os
import sys
from sklearn.model_selection import train_test_split
import tensorflow as tf


print("file started")
EPOCHS = 10
IMG_WIDTH = 100
IMG_HEIGHT = 100
NUM_CATEGORIES = 2
TEST_SIZE = 0.4

def main():

    print("Starting cat vs dog classification...")
    if len(sys.argv) != 2:
        sys.exit("Usage: python cat_v_dog.py data_directory")
    
    images, labels = load_data(sys.argv[1])

    labels = tf.keras.utils.to_categorical(labels)

    x_train, x_test, y_train, y_test = train_test_split(
        np.array(images), np.array(labels), test_size=0.4
    )

    model = get_model()

    model.fit(x_train, y_train, epochs = 10)
    model.evaluate(x_test, y_test, verbose=2)

    


def load_data(data_dir):
    """
    Load image data from directory `data_dir`.

    Assume `data_dir` has two directories, named 'cats' and 'dogs'. Inside
    each of these directories will be some number of image files.

    Return tuple `(images, labels)`. `images` should be a list of all
    of the images in the data directory, where each image is formatted as a
    numpy ndarray with dimensions IMG_WIDTH x IMG_HEIGHT x 3. `labels` should
    be a list of integer labels, representing the categories for each of the
    corresponding `images`.
    """

    images = []
    labels = []

    for categories in range(NUM_CATEGORIES):
        category = "Cat" if categories == 0 else "Dog"
        path = os.path.join(data_dir, category)
        for img in os.listdir(path):
            
            
            img_path = os.path.join(path, img)
            image = cv2.imread(img_path)

            if image is None:
                print("Image is None, skipping...")
                continue
            
            image = cv2.resize(image, (IMG_WIDTH, IMG_HEIGHT))
            image = image / 255.0
            images.append(image)
            labels.append(categories)

    return images, labels

def get_model():
    """
    Returns a compiled convolutional neural network model. Assume that the
    `input_shape` of the first layer is `(IMG_WIDTH, IMG_HEIGHT, 3)`.
    The output layer should have `NUM_CATEGORIES` units, one for each category.
    """
    
    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(
            32, (3, 3), activation="relu", input_shape=(IMG_WIDTH, IMG_HEIGHT, 3)
        ),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        tf.keras.layers.Conv2D(
            64, (3, 3), activation="relu"
        ),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        tf.keras.layers.Conv2D(
            128, (3, 3), activation="relu"
        ),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.Dense(NUM_CATEGORIES, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model

if __name__ == "__main__":
    main()