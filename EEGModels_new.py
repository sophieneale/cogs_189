import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input, Dense, Activation, Dropout, SpatialDropout2D,
    Conv2D, SeparableConv2D, DepthwiseConv2D,
    AveragePooling2D, BatchNormalization, Flatten
)
from tensorflow.keras.constraints import max_norm


def EEGNet(nb_classes, Chans=64, Samples=128,
    dropoutRate=0.5, kernLength=64, F1=8,
    D=2, F2=None, norm_rate=0.25, dropoutType="Dropout"):

    """
    Inputs:
      nb_classes      : int, number of classes to classify
      Chans, Samples  : number of channels and time points in the EEG data
      dropoutRate     : dropout fraction
      kernLength      : length of temporal convolution in first layer. We found
                        that setting this to be half the sampling rate worked
                        well in practice. For the SMR dataset in particular
                        since the data was high-passed at 4Hz we used a kernel
                        length of 32.     
      F1, F2          : number of temporal filters (F1) and number of pointwise
                        filters (F2) to learn. Default: F1 = 8, F2 = F1 * D. 
      D               : number of spatial filters to learn within each temporal
                        convolution. Default: D = 2
      dropoutType     : Either SpatialDropout2D or Dropout, passed as a string.
      """

    if F2 is None:
        F2 = F1 * D

    if dropoutType == "SpatialDropout2D":
        dropoutLayer = SpatialDropout2D
    elif dropoutType == "Dropout":
        dropoutLayer = Dropout
    else:
        raise ValueError("dropoutType must be 'SpatialDropout2D' or 'Dropout'")

    inputs = Input(shape=(Chans, Samples, 1))

    # Block 1
    block1 = Conv2D(filters=F1, kernel_size=(1, kernLength), padding="same", use_bias=False)(inputs)

    block1 = BatchNormalization()(block1)

    block1 = DepthwiseConv2D(kernel_size=(Chans, 1),use_bias=False, depth_multiplier=D, depthwise_constraint=max_norm(1.0))(block1)

    block1 = BatchNormalization()(block1)
    block1 = Activation("elu")(block1)
    block1 = AveragePooling2D(pool_size=(1, 4))(block1)
    block1 = dropoutLayer(dropoutRate)(block1)

    # Block 2
    block2 = SeparableConv2D(filters=F2, kernel_size=(1, 16), padding="same", use_bias=False)(block1)

    block2 = BatchNormalization()(block2)
    block2 = Activation("elu")(block2)
    block2 = AveragePooling2D(pool_size=(1, 8))(block2)
    block2 = dropoutLayer(dropoutRate)(block2)

    # Classification
    flatten = Flatten(name="flatten")(block2)

    dense = Dense(nb_classes, name="dense", kernel_constraint=max_norm(norm_rate))(flatten)

    softmax = Activation("softmax", name="softmax")(dense)

    return Model(inputs=inputs, outputs=softmax, name="EEGNet")

