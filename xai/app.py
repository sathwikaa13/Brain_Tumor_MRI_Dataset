import os
import numpy as np
import tensorflow  as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint

# Constants -> defining the required the path of the dataset
IMG_SIZE = (244, 244) # CNN algo/model they  
BATCH_SIZE = 32       # 32 img
EPOCHS = 10           #10 timesc3
DATA_DIR = r"C:\Users\Hello\OneDrive\Desktop\Brain Tumor MRI Dataset\dataset"
  #providing path of our dataset

#Data loaders
datagen = ImageDataGenerator(rescale=1./255)

training_data = datagen.flow_from_directory(os.path.join(DATA_DIR, 'Training'), target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='binary')
testing_data = datagen.flow_from_directory(os.path.join(DATA_DIR, 'Testing'), target_size=IMG_SIZE, batch_size=1, class_mode='binary', shuffle=False)

#CNN Model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=IMG_SIZE + (3,)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dropout(0.5),
    Dense(128, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

#Train
model.fit(training_data, epochs=EPOCHS)

#Save
model.save('model/medical_model.h5')

#Evaluate
loss, acc = model.evaluate(testing_data)
print(f"Test Accuracy: {acc*100:.2f}%")