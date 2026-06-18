# -*- coding: utf-8 -*-
import os
import sys

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, BatchNormalization, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator

DATASET_PATH = r"C:\Users\KiTE\OneDrive\Desktop\python\day 13\Dataset"


def locate_dataset_dirs(base_path):
    """
    Dataset path-kulla irukura 'train' matrum 'valid' folders-ah kandupidiya logic.
    """
    train_dir = None
    valid_dir = None

    for root, dirs, files in os.walk(base_path):
        name = os.path.basename(root).lower()
        if name == 'train':
            train_dir = root
        elif name in {'valid', 'validation'}:
            valid_dir = root

        if train_dir and valid_dir:
            break

    return train_dir, valid_dir


def build_model(num_classes):
    model = Sequential()

    model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(128, 128, 3)))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(BatchNormalization())

    model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(BatchNormalization())

    model.add(Conv2D(96, kernel_size=(3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(BatchNormalization())

    model.add(Conv2D(32, kernel_size=(3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(BatchNormalization())

    model.add(Dropout(0.2))
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.3))

    model.add(Dense(num_classes, activation='softmax'))
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def main():
    print(f'Checking for local dataset at: {DATASET_PATH}')
    
    if not os.path.exists(DATASET_PATH):
        print(f"Error: Path '{DATASET_PATH}' kedaikala. Path peyar correct-ah iruka-nu check pannunga.")
        sys.exit(1)

    train_dir, valid_dir = locate_dataset_dirs(DATASET_PATH)
    if not train_dir or not valid_dir:
        print("Could not locate 'train' and 'valid' folders under:", DATASET_PATH)
        print("Unga dataset folder-kulla 'train' and 'valid' sub-folders irukanu check pannunga.")
        sys.exit(1)

    print(f"Found Train Directory: {train_dir}")
    print(f"Found Validation Directory: {valid_dir}")

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
    )

    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    training_set = train_datagen.flow_from_directory(
        train_dir,
        target_size=(128, 128),
        batch_size=32,
        class_mode='categorical',
    )
    print('Training class labels:', training_set.class_indices)

    test_set = test_datagen.flow_from_directory(
        valid_dir,
        target_size=(128, 128),
        batch_size=32,
        class_mode='categorical',
    )
    print('Validation class labels:', test_set.class_indices)

    if training_set.num_classes != test_set.num_classes:
        print('Warning: training and validation sets do not contain the same number of classes.')

    model = build_model(training_set.num_classes)

    steps_per_epoch = max(1, training_set.samples // training_set.batch_size)
    validation_steps = max(1, test_set.samples // test_set.batch_size)

    # Epochs 2 iruku, model complete-ah train aaganum na primary training ku apram yethிக்கலாம்.
    model.fit(
        training_set,
        steps_per_epoch=steps_per_epoch,
        epochs=5,
        validation_data=test_set,
        validation_steps=validation_steps,
    )

    model_json = model.to_json()
    with open('leaf_disease_architecture.json', 'w', encoding='utf-8') as json_file:
        json_file.write(model_json)
    print('Saved model architecture to leaf_disease_architecture.json')

    model.save_weights('leaf_disease_weights.weights.h5')
    print('Saved model weights to leaf_disease_weights.weights.h5')


if __name__ == '__main__':
    main()