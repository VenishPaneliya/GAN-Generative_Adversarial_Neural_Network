"""Conditional DCGAN generator and discriminator.

Both networks take the class as a one-hot vector (rather than an integer Embedding) so the
serving side can feed *soft* labels, e.g. 60% Sneaker + 40% Ankle boot, to morph between
classes. A Dense layer on a one-hot vector is mathematically an embedding lookup.

The generator uses only built-in Keras layers, so the served ``generator.keras`` loads with no
custom code. The discriminator (needed only to resume training) has one custom layer,
``MinibatchStdDev``, which is registered so ``keras.models.load_model`` finds it.
"""

from __future__ import annotations

import keras
from keras import layers, ops

from .config import IMAGE_SIZE, LATENT_DIM, NUM_CLASSES


@keras.saving.register_keras_serializable(package="fashiongan")
class MinibatchStdDev(layers.Layer):
    """Appends one feature map holding the batch's average per-feature standard deviation.

    Without it the discriminator judges each image alone, so a generator that ignores its noise
    and draws one garment per class is never penalised (intra-class mode collapse). With it, a
    batch of near-identical fakes has a visibly smaller std than a batch of real images.
    """

    def call(self, x):
        std = ops.sqrt(ops.var(x, axis=0) + 1e-8)  # (H, W, C) across the batch
        stat = ops.mean(std)
        shape = ops.shape(x)
        feature = ops.ones((shape[0], shape[1], shape[2], 1), dtype=x.dtype) * stat
        return ops.concatenate([x, feature], axis=-1)

    def compute_output_shape(self, input_shape):
        return (*input_shape[:-1], input_shape[-1] + 1)


def build_generator(latent_dim: int = LATENT_DIM, num_classes: int = NUM_CLASSES) -> keras.Model:
    noise = keras.Input(shape=(latent_dim,), name="noise")
    label = keras.Input(shape=(num_classes,), name="label")

    embedded = layers.Dense(64, name="label_embedding")(label)
    x = layers.Concatenate(name="condition")([noise, embedded])

    # Channel widths are sized so an epoch over 70k images takes minutes on a laptop CPU.
    x = layers.Dense(7 * 7 * 128, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.Reshape((7, 7, 128))(x)

    # Kernel 4 with stride 2 divides evenly, which avoids checkerboard artifacts.
    x = layers.Conv2DTranspose(64, 4, strides=2, padding="same", use_bias=False)(x)  # 14x14
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    x = layers.Conv2DTranspose(32, 4, strides=2, padding="same", use_bias=False)(x)  # 28x28
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    image = layers.Conv2D(1, 5, padding="same", activation="tanh", name="image")(x)
    return keras.Model([noise, label], image, name="generator")


def build_discriminator(num_classes: int = NUM_CLASSES) -> keras.Model:
    image = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1), name="image")
    label = keras.Input(shape=(num_classes,), name="label")

    # Project the label to an extra image channel.
    label_map = layers.Dense(IMAGE_SIZE * IMAGE_SIZE, name="label_projection")(label)
    label_map = layers.Reshape((IMAGE_SIZE, IMAGE_SIZE, 1))(label_map)
    x = layers.Concatenate(name="condition")([image, label_map])

    x = layers.Conv2D(64, 4, strides=2, padding="same")(x)  # 14x14
    x = layers.LeakyReLU(0.2)(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Conv2D(128, 4, strides=2, padding="same")(x)  # 7x7
    x = layers.LeakyReLU(0.2)(x)
    x = layers.Dropout(0.3)(x)

    x = MinibatchStdDev(name="minibatch_stddev")(x)
    x = layers.Conv2D(128, 3, padding="same")(x)
    x = layers.LeakyReLU(0.2)(x)

    x = layers.Flatten()(x)
    logit = layers.Dense(1, name="logit")(x)  # raw logit; loss uses from_logits=True
    return keras.Model([image, label], logit, name="discriminator")
