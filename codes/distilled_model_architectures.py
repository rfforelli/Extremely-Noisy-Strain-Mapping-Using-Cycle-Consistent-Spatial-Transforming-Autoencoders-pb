import keras
from keras import layers
from keras import activations
from tensorflow.keras.optimizers   import Adam
from keras.layers import Conv2D, Dense, BatchNormalization, MaxPooling2D, Activation, Flatten, AveragePooling2D
from qkeras.qlayers import QDense, QActivation
from qkeras.qconvolutional import QConv2D
from qkeras.qpooling import QAveragePooling2D
from qkeras.quantizers import quantized_bits, quantized_relu


############# Non-quantized models #############

def distilled_conv1():
    inputs = keras.Input(shape=(120, 120, 1))
    x = AveragePooling2D((4, 4),strides=4)(inputs)
    x = Conv2D(30, (3, 3))(x)
    x = BatchNormalization(fused=False)(x)
    x = Activation(activation='relu')(x)
    x = Conv2D(30, (3, 3))(x)
    x = BatchNormalization(fused=False)(x)
    x = Activation(activation='relu')(x)
    x = MaxPooling2D((4, 4))(x)
    x = Flatten()(x)
    x = Dense(32)(x)
    x = BatchNormalization(fused=False)(x)
    x = Activation(activation='relu')(x)
    x = Dense(6)(x)
   
    model = keras.Model(inputs, x)
    return model


def distilled_mlp1():

    inputs = keras.Input(shape=(120,120, 1), name='input_1')
    x = AveragePooling2D((4, 4),strides=4)(inputs)
    x = Flatten()(x)
    
    x = Dense(64)(x)
    x = BatchNormalization()(x)
    x = Activation(activation='relu')(x)
        
    x = Dense(64)(x)
    x = BatchNormalization()(x)
    x = Activation(activation='relu')(x)
    
    x = Dense(32)(x)
    x = BatchNormalization()(x)
    x = Activation(activation='relu')(x)
    
    x = Dense(16)(x)
    x = BatchNormalization()(x)
    x = Activation(activation='relu')(x)

    x = Dense(6)(x) # 6 elements to describe the transformation
    return keras.Model(inputs, x)



############# QAT models #############

def quantized_distilled_conv1():
    kwargs = {'kernel_quantizer': quantized_bits(8,0,alpha=1),
              'bias_quantizer': quantized_bits(8,0,alpha=1), 
              'kernel_initializer': 'lecun_uniform', 
          }
    
    inputs = keras.Input(shape=(120, 120, 1), name="input_1")
    x = AveragePooling2D((4, 4),strides=4)(inputs)
    
    x = QConv2D(30, (3, 3),**kwargs)(x)
    x = BatchNormalization()(x)
    x = QActivation(activation=quantized_relu(8,3))(x)
    
    x = QConv2D(30, (3, 3),**kwargs)(x)
    x = BatchNormalization()(x)
    x = QActivation(activation=quantized_relu(8,3))(x)
    
    x = MaxPooling2D((4, 4))(x)
    x = Flatten()(x)
    
    x = QDense(32,**kwargs)(x)
    x = BatchNormalization()(x)
    x = QActivation(activation=quantized_relu(8,3))(x)
    
    x = QDense(6,**kwargs)(x)
    return keras.Model(inputs, x)


def quantized_distilled_folded_conv1(): #BN folded into Denses & Conv2ds
    kwargs = {'kernel_quantizer': quantized_bits(12,4,alpha=1),
              'bias_quantizer': quantized_bits(12,4,alpha=1), 
              'kernel_initializer': 'lecun_uniform', 
          }
    
    inputs = keras.Input(shape=(120, 120, 1), name="input_1")
    x = AveragePooling2D((4, 4),strides=4)(inputs)
    
    x = QConv2D(30, (3, 3),**kwargs)(x)
    x = QActivation(activation=quantized_relu(8,3))(x)
    
    x = QConv2D(30, (3, 3),**kwargs)(x)
    x = QActivation(activation=quantized_relu(8,3))(x)
    
    x = MaxPooling2D((4, 4))(x)
    x = Flatten()(x)
    
    x = QDense(32,**kwargs)(x)
    x = QActivation(activation=quantized_relu(8,3))(x)
    
    x = QDense(6,**kwargs)(x)
   
    return keras.Model(inputs, x)


def quantized_distilled_mlp1():
    kwargs = {'kernel_quantizer': quantized_bits(8,0,alpha=1),
              'bias_quantizer': quantized_bits(8,0,alpha=1), 
              'kernel_initializer': 'lecun_uniform', 
          }
    
    inputs = keras.Input(shape=(120,120, 1), name='input_1')
    x = AveragePooling2D((4, 4),strides=4)(inputs)
    x = Flatten()(x)
    
    x = QDense(64,**kwargs)(x)
    x = BatchNormalization()(x)
    x = QActivation(activation=quantized_relu(8,4))(x)
        
    x = QDense(64,**kwargs)(x)
    x = BatchNormalization()(x)
    x = QActivation(activation=quantized_relu(8,4))(x)
    
    x = QDense(32,**kwargs)(x)
    x = BatchNormalization()(x)
    x = QActivation(activation=quantized_relu(8,4))(x)

    x = QDense(16,**kwargs)(x)
    x = BatchNormalization()(x)
    x = QActivation(activation=quantized_relu(8,4))(x)

    x = QDense(6,**kwargs)(x)
    return keras.Model(inputs, x)


def quantized_distilled_folded_mlp1(): #BN folded into Denses
    kwargs = {'kernel_quantizer': quantized_bits(12,6,alpha=1),
              'bias_quantizer': quantized_bits(12,6,alpha=1), 
              'kernel_initializer': 'lecun_uniform', 
          }
    
    inputs = keras.Input(shape=(120,120, 1), name='input_1')
    x = AveragePooling2D((4, 4),strides=4)(inputs)
    x = Flatten()(x)
    
    x = QDense(64,**kwargs)(x)
    x = QActivation(activation=quantized_relu(8,4))(x)
        
    x = QDense(64,**kwargs)(x)
    x = QActivation(activation=quantized_relu(8,4))(x)
    
    x = QDense(32,**kwargs)(x)
    x = QActivation(activation=quantized_relu(8,4))(x)

    x = QDense(16,**kwargs)(x)
    x = QActivation(activation=quantized_relu(8,4))(x)

    x = QDense(6,**kwargs)(x)
    return keras.Model(inputs, x)
