"""Read trusted upstream HDF5 weights without executing serialized Lambda code."""
import importlib.util
import os
from pathlib import Path
import sys
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import numpy as np
import tensorflow as tf
from tensorflow import keras

tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)
source, checkpoint, output = map(Path, sys.argv[1:4])
spec = importlib.util.spec_from_file_location('official_author_model', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
model = module.TripletNet().feature_extractor((2,102,62,1))
model.load_weights(str(checkpoint))
layers = [layer for layer in model.layers if isinstance(layer, (keras.layers.Conv2D, keras.layers.Dense))]
convs = sorted([layer for layer in layers if isinstance(layer, keras.layers.Conv2D)], key=lambda layer:int(layer.name.rsplit('_',1)[-1]) if '_' in layer.name else -1)
dense = sorted([layer for layer in layers if isinstance(layer, keras.layers.Dense)], key=lambda layer:int(layer.name.rsplit('_',1)[-1]) if '_' in layer.name else -1)
values = {}
for index, layer in enumerate(convs+dense):
    values[f'w{index}'], values[f'b{index}'] = layer.get_weights()
x = np.random.default_rng(65066).normal(size=(3,102,62,1)).astype(np.float32)
values['x'] = x
values['output'] = model(x, training=False).numpy()
np.savez(output, **values)
print('Official author checkpoint loaded; tensor count', len(convs+dense), flush=True)
