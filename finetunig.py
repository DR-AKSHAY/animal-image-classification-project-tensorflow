import tensorflow as tf
from tensorflow.keras.applications import ResNet50 

print("Tensorflow version:", tf.__version__)

print("Loading ResNet50 model...")

model = ResNet50(
    weights= "imagenet",
    include_top=True
)

print("ResNet50 loaded successfully!")


# model.summary()
import os
import numpy as np 


from tensorflow.keras.applications.resnet50 import (
    preprocess_input,
    decode_predictions
)

from tensorflow.keras.utils import load_img, img_to_array

image_folder = "animal_photos"
image_files = [
    file for file in os.listdir(image_folder)
    if file.lower().endswith((".jpg", ".jpeg", ".png"))
]

print("\nStarting animal image classification...\n")

# Step 1: processing every images
for filename in image_files:
    image_path = os.path.join(image_folder, filename)

    try:

        # load imgaes
        img = load_img(
            image_path,
            target_size=(224, 224)
        )
        #  Convert image into array
        img_array = img_to_array(img)

        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)

        # Preprocess image
        img_array = preprocess_input(img_array)

        # Predict
        predictions = model.predict(img_array, verbose=0)

        # Get top 3 predictions
        results = decode_predictions(
            predictions, top=10
        )[0]

        # Display results
        print("=" * 45)
        print("Image:", filename)
        print("-" * 45)

        for _, label, confidence in results:
            print(f"{label}: {confidence * 100:.2f}%")

    except Exception as e:
        print("Error processing", filename, ":", e)

print("\nimages classification processed successfully!")



