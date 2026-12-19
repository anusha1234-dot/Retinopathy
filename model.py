"""
Phase 3 (Step 6): Custom 4-Block CNN Architecture built from scratch.

Architecture:
    Input (224 x 224 x 3)
    -> Conv(32)  -> BatchNorm -> ReLU -> MaxPool
    -> Conv(64)  -> BatchNorm -> ReLU -> MaxPool
    -> Conv(128) -> BatchNorm -> ReLU -> MaxPool
    -> Conv(256) -> BatchNorm -> ReLU -> MaxPool
    -> GlobalAveragePooling2D
    -> Dense(128, ReLU) -> Dropout(0.5)
    -> Dense(5, softmax)
"""

from tensorflow.keras import layers, models


def conv_block(x, filters, block_num):
    """Create one feature-extraction block: Conv2D -> BatchNorm -> ReLU -> MaxPool."""
    # WHY Conv2D(3x3, padding="same")? Small 3x3 filters capture local retinal edges & lesions,
    # and padding="same" keeps output width/height unchanged before pooling.
    # WHY use_bias=False? BatchNormalization already subtracts mean & adds its own learnable shift (beta),
    # so a Conv bias would be redundant.
    x = layers.Conv2D(
        filters,
        kernel_size=(3, 3),
        padding="same",
        use_bias=False,
        name=f"conv_{block_num}",
    )(x)
    # WHY BatchNormalization? Rescales each batch's feature maps to zero mean / unit variance,
    # preventing exploding/vanishing gradients and speeding up convergence.
    x = layers.BatchNormalization(name=f"bn_{block_num}")(x)
    # WHY ReLU? Replaces negative values with 0 (max(0, x)) so the network learns non-linear patterns.
    # Note: relu_4 is saved by name because Grad-CAM reads its gradients to highlight lesion regions.
    x = layers.Activation("relu", name=f"relu_{block_num}")(x)
    # WHY MaxPooling2D(2x2)? Takes the strongest activation in each 2x2 patch, cutting H & W in half
    # (224 -> 112 -> 56 -> 28 -> 14) to shrink computation and keep dominant lesion features.
    x = layers.MaxPooling2D(pool_size=(2, 2), name=f"pool_{block_num}")(x)
    return x


def build_cnn_model(input_shape=(224, 224, 3), num_classes=5):
    """Build and return the custom 4-block CNN model (fixed at 423,397 parameters)."""
    # Input expects a [0, 1] normalized 224x224 RGB retinal image
    inputs = layers.Input(shape=input_shape, name="input_image")

    # WHY double filters (32 -> 64 -> 128 -> 256)? Early blocks detect simple edges/vessels with fewer
    # filters; deeper blocks have smaller 14x14 maps and need more filters for complex lesions.
    x = inputs
    for idx, filters in enumerate([32, 64, 128, 256], start=1):
        x = conv_block(x, filters, block_num=idx)

    # WHY GlobalAveragePooling2D instead of Flatten()?
    # Flatten() on 14x14x256 creates 50,176 features -> ~6.4M Dense parameters (huge overfitting!).
    # GAP averages each of the 256 14x14 maps into 1 number -> only 256 features -> 423,397 total params.
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    # Dense(128, ReLU) learns non-linear combinations of the 256 extracted retinal features
    x = layers.Dense(128, activation="relu", name="dense_128")(x)
    # WHY Dropout(0.5)? Randomly zeroes 50% of neurons during training (turned off during testing),
    # forcing the CNN to learn redundant cues instead of memorizing specific training images.
    x = layers.Dropout(0.5, name="dropout")(x)
    # WHY Softmax(5)? Converts 5 raw scores into probabilities between 0 and 1 that sum to 1.0 (Grades 0..4).
    outputs = layers.Dense(num_classes, activation="softmax", name="output_probs")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="DR_Custom_CNN")
    return model


if __name__ == "__main__":
    model = build_cnn_model()
    model.summary()
