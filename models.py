import argparse

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, regularizers

import config as cfg

BACKBONE_BUILDERS = {
    "vgg16": keras.applications.VGG16,
    "resnet50": keras.applications.ResNet50,
    "mobilenetv2": keras.applications.MobileNetV2,
    "efficientnetb0": keras.applications.EfficientNetB0,
}

FINE_TUNE_START_LAYERS = {
    "vgg16": "block5_conv1",
    "resnet50": "conv5_block1_1_conv",
    "mobilenetv2": "block_14_expand",
    "efficientnetb0": "block6a_expand_conv",
}


def _transfer_head(x):
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.5, name="dropout")(x)
    return layers.Dense(cfg.NUM_CLASSES, activation="softmax", name="classifier")(x)


def build_transfer_model(model_key, weights="imagenet"):
    backbone_cls = BACKBONE_BUILDERS[model_key]
    base = backbone_cls(
        weights=weights,
        include_top=False,
        input_shape=cfg.INPUT_SHAPE,
    )
    base.trainable = False
    outputs = _transfer_head(base.output)
    return models.Model(
        inputs=base.input,
        outputs=outputs,
        name=f"colon_{model_key}",
    )


def build_custom_cnn():
    inputs = layers.Input(shape=cfg.INPUT_SHAPE, name="input_image")
    x = inputs

    for idx, filters in enumerate((32, 64, 128), start=1):
        x = layers.Conv2D(
            filters, (3, 3), activation="relu", padding="same", name=f"conv{idx}"
        )(x)
        x = layers.MaxPooling2D((2, 2), name=f"pool{idx}")(x)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.5, name="dropout")(x)
    x = layers.Dense(64, activation="relu", name="dense_refine")(x)
    outputs = layers.Dense(cfg.NUM_CLASSES, activation="softmax", name="classifier")(x)
    return models.Model(inputs=inputs, outputs=outputs, name="colon_custom_cnn")


def build_adv_custom_cnn():
    inputs = layers.Input(shape=cfg.INPUT_SHAPE, name="input_image")
    x = inputs

    for idx, filters in enumerate((32, 64, 128, 256), start=1):
        # Omit Conv2D bias since BatchNormalization supplies a learnable offset
        x = layers.Conv2D(
            filters, (3, 3), padding="same", use_bias=False, name=f"conv{idx}"
        )(x)
        x = layers.BatchNormalization(name=f"bn{idx}")(x)
        x = layers.Activation("relu", name=f"relu{idx}")(x)
        x = layers.MaxPooling2D((2, 2), name=f"pool{idx}")(x)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(
        128,
        activation="relu",
        kernel_regularizer=regularizers.l2(cfg.L2_REG),
        name="dense_refine",
    )(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(0.5, name="dropout")(x)
    outputs = layers.Dense(cfg.NUM_CLASSES, activation="softmax", name="classifier")(x)
    return models.Model(inputs=inputs, outputs=outputs, name="colon_adv_custom_cnn")


def build_model(model_key, weights="imagenet"):
    if model_key in BACKBONE_BUILDERS:
        return build_transfer_model(model_key, weights=weights)
    if model_key == "custom_cnn":
        return build_custom_cnn()
    if model_key == "adv_custom_cnn":
        return build_adv_custom_cnn()
    raise ValueError(f"Unknown model key: {model_key!r}")


def unfreeze_top_block(model, model_key):
    if model_key not in FINE_TUNE_START_LAYERS:
        return 0

    head_names = {"gap", "dense_refine", "head_bn", "dropout", "classifier"}
    target_start = FINE_TUNE_START_LAYERS[model_key]
    unfreeze = False
    unfrozen = 0

    for layer in model.layers:
        if layer.name == target_start:
            unfreeze = True
        if not unfreeze or layer.name in head_names:
            continue
        # Keep BatchNorm frozen during fine-tuning so ImageNet running stats remain stable
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True
            unfrozen += 1
    return unfrozen


def load_saved_model(path):
    return keras.models.load_model(path)


def count_parameters(model):
    trainable = int(sum(np.prod(v.shape) for v in model.trainable_weights))
    non_trainable = int(sum(np.prod(v.shape) for v in model.non_trainable_weights))
    return trainable + non_trainable, trainable, non_trainable


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Verify forward pass, parameter counts, and Grad-CAM target layers."
    )
    parser.add_argument("--device", default=None, choices=["cpu", "gpu"])
    parser.add_argument(
        "--imagenet",
        action="store_true",
        help="Download ImageNet weights for transfer backbones during the check",
    )
    args = parser.parse_args()

    device_label = cfg.configure_tf(args.device)
    weights = "imagenet" if args.imagenet else None
    dummy_x = tf.zeros((2, *cfg.INPUT_SHAPE), dtype=tf.float32)

    print(f"Checking all 6 architectures on {device_label} (weights={weights})\n")
    for key in cfg.MODEL_KEYS:
        model = build_model(key, weights=weights)
        out = model(dummy_x, training=False)
        if np.isnan(out.numpy()).any():
            raise RuntimeError(f"NaN output detected in {key}.")

        gradcam_layer = cfg.MODEL_DEFAULTS[key]["gradcam_layer"]
        _ = model.get_layer(gradcam_layer)

        total, trainable, _ = count_parameters(model)
        print(
            f"{cfg.MODEL_LABELS[key]:20s} | Total: {total:>10,} | "
            f"Trainable: {trainable:>9,} | Out: {tuple(out.shape)} | "
            f"Grad-CAM: {gradcam_layer}"
        )
        keras.backend.clear_session()
