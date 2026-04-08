from tensorflow import keras
import matplotlib.pyplot as plt
from PIL import Image

def build_model():
    inputdata = keras.Input(shape=(256, 256, 1))
    
    # 添加L2正则化
    final = keras.layers.Conv2D(32, (3, 3), padding="same", 
                               kernel_regularizer=keras.regularizers.l2(0.0006))(inputdata)
    final = keras.layers.BatchNormalization()(final)
    final = keras.layers.ReLU()(final)
    final = keras.layers.MaxPooling2D((2, 2), strides=(2, 2))(final)
    
    final = keras.layers.Conv2D(16, (3, 3), padding="same", 
                               kernel_regularizer=keras.regularizers.l2(0.0006))(final)
    final = keras.layers.BatchNormalization()(final)
    final = keras.layers.ReLU()(final)
    final = keras.layers.MaxPooling2D((2, 2), strides=(2, 2))(final)
    
    final = keras.layers.Conv2D(8, (3, 3), padding="same", 
                               kernel_regularizer=keras.regularizers.l2(0.0006))(final)
    final = keras.layers.BatchNormalization()(final)
    final = keras.layers.ReLU()(final)
    final = keras.layers.MaxPooling2D((2, 2), strides=(2, 2))(final)
    
    final = keras.layers.Conv2D(16, (3, 3), padding="same", 
                               kernel_regularizer=keras.regularizers.l2(0.0006))(final)
    final = keras.layers.BatchNormalization()(final)
    final = keras.layers.ReLU()(final)
    
    # 添加Dropout层
    final = keras.layers.Dropout(0.3)(final)
    
    final = keras.layers.Flatten()(final)
    final = keras.layers.Dense(64, activation='relu', 
                              kernel_regularizer=keras.regularizers.l2(0.0006))(final)
    
    # 添加Dropout层
    final = keras.layers.Dropout(0.3)(final)
    
    final = keras.layers.Dense(2)(final)
    final = keras.layers.Softmax()(final)

    model = keras.Model(inputs=inputdata, outputs=final)
    optimizer = keras.optimizers.Adam(
        learning_rate=0.0006, beta_1=0.9, beta_2=0.999, epsilon=1e-08)
    model.compile(loss='sparse_categorical_crossentropy',
                  optimizer=optimizer,
                  metrics=['accuracy'])
    return model

# 构建模型
model = build_model()

# 生成模型流程图
keras.utils.plot_model(model, to_file='model.png', show_shapes=True, show_layer_names=True)

# 显示生成的图片
img = Image.open('model.png')
plt.rcParams['figure.dpi'] = 300
plt.imshow(img)
plt.axis('off')
plt.show()