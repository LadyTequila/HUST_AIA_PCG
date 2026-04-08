from tensorflow import keras

def build_model_with_transfer(pretrained_model_path):
    # 加载预训练的二分类模型
    pretrained_model = keras.models.load_model(pretrained_model_path)
    
    # 创建新模型的输入层
    inputdata = keras.Input(shape=(256, 256, 1), name="input_layer")
    
    # 创建迁移层并设置权重
    # 第一层块
    conv1 = keras.layers.Conv2D(32, (3, 3), padding="same", 
                              kernel_regularizer=keras.regularizers.l2(0.0006),
                              name="transfer_conv1")
    bn1 = keras.layers.BatchNormalization(name="transfer_bn1")
    relu1 = keras.layers.ReLU(name="transfer_relu1")
    pool1 = keras.layers.MaxPooling2D((2, 2), strides=(2, 2), name="transfer_pool1")
    
    # 第二层块
    conv2 = keras.layers.Conv2D(16, (3, 3), padding="same", 
                              kernel_regularizer=keras.regularizers.l2(0.0006),
                              name="transfer_conv2")
    bn2 = keras.layers.BatchNormalization(name="transfer_bn2")
    relu2 = keras.layers.ReLU(name="transfer_relu2")
    pool2 = keras.layers.MaxPooling2D((2, 2), strides=(2, 2), name="transfer_pool2")
    
    # 构建迁移部分
    x = conv1(inputdata)
    x = bn1(x)
    x = relu1(x)
    x = pool1(x)
    
    x = conv2(x)
    x = bn2(x)
    x = relu2(x)
    x = pool2(x)
    
    # 设置预训练权重
    # 第一卷积块
    pretrained_conv1 = pretrained_model.layers[1]
    conv1.set_weights(pretrained_conv1.get_weights())
    
    pretrained_bn1 = pretrained_model.layers[2]
    bn1.set_weights(pretrained_bn1.get_weights())
    
    # 第二卷积块
    pretrained_conv2 = pretrained_model.layers[5]
    conv2.set_weights(pretrained_conv2.get_weights())
    
    pretrained_bn2 = pretrained_model.layers[6]
    bn2.set_weights(pretrained_bn2.get_weights())
    
    # 冻结迁移层
    conv1.trainable = False
    bn1.trainable = False
    conv2.trainable = False
    bn2.trainable = False
    
    # 添加新的卷积层
    x = keras.layers.Conv2D(8, (3, 3), padding="same", 
                           kernel_regularizer=keras.regularizers.l2(0.0006),
                           name="new_conv1")(x)
    x = keras.layers.BatchNormalization(name="new_bn1")(x)
    x = keras.layers.ReLU(name="new_relu1")(x)
    x = keras.layers.MaxPooling2D((2, 2), strides=(2, 2), name="new_pool1")(x)
    
    x = keras.layers.Conv2D(16, (3, 3), padding="same", 
                           kernel_regularizer=keras.regularizers.l2(0.0006),
                           name="new_conv2")(x)
    x = keras.layers.BatchNormalization(name="new_bn2")(x)
    x = keras.layers.ReLU(name="new_relu2")(x)
    
    # 添加Dropout层
    x = keras.layers.Dropout(0.3, name="dropout1")(x)
    
    # 展平层
    x = keras.layers.Flatten(name="flatten")(x)
    
    # 全连接层
    x = keras.layers.Dense(64, activation='relu', 
                          kernel_regularizer=keras.regularizers.l2(0.0006),
                          name="dense1")(x)
    x = keras.layers.Dropout(0.3, name="dropout2")(x)
    
    # 输出层（四分类）
    outputs = keras.layers.Dense(4, activation='softmax', name="output")(x)

    # 创建模型
    model = keras.Model(inputs=inputdata, outputs=outputs)
    
    # 编译模型
    optimizer = keras.optimizers.Adam(
        learning_rate=0.0003,  # 使用更小的学习率进行微调
        beta_1=0.9, 
        beta_2=0.999, 
        epsilon=1e-08
    )
    model.compile(
        loss='sparse_categorical_crossentropy',
        optimizer=optimizer,
        metrics=['accuracy']
    )
    
    return model