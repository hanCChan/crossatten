"""Run in the existing TensorFlow-only parity environment, without Torch."""
import ast
import importlib.util
import os
from pathlib import Path
import sys
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import numpy as np
import tensorflow as tf
from tensorflow import keras

tf.config.threading.set_inter_op_parallelism_threads(2)
tf.config.threading.set_intra_op_parallelism_threads(2)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference(method, base):
    keras.backend.clear_session()
    if method == 'triplet':
        source = load(base / 'lora_official/Openset_RFFI_TIFS/deep_learning_models.py', 'native_triplet_reference')
        return source.TripletNet().feature_extractor((2, 102, 62, 1))
    if method == 'length':
        source = load(base / 'length_official/deep_learning_models.py', 'native_length_reference')
        return source.FCN_model(10)
    source = base / 'wisig_official/py/d003_ManyRx_nrx.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'create_net')
    namespace = dict(keras=keras, n_tx=10, **vars(keras.layers), Model=keras.Model)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['create_net']()


def main():
    directory = Path(sys.argv[1])
    base = Path(sys.argv[2])
    for method in ('triplet', 'length', 'wifi'):
        model = reference(method, base)
        with np.load(directory / (method + '_input.npz')) as pack:
            x = pack['x']
            layers = [layer for layer in model.layers if isinstance(layer, (keras.layers.Conv2D, keras.layers.Dense))]
            convs = sorted([layer for layer in layers if isinstance(layer, keras.layers.Conv2D)], key=lambda layer: int(layer.name.rsplit('_', 1)[-1]) if '_' in layer.name else -1)
            dense = sorted([layer for layer in layers if isinstance(layer, keras.layers.Dense)], key=lambda layer: int(layer.name.rsplit('_', 1)[-1]) if '_' in layer.name else -1)
            for index, layer in enumerate(convs + dense):
                weights = [pack[f'w{index}'], pack[f'b{index}']]
                if [value.shape for value in weights] != [value.shape for value in layer.get_weights()]:
                    raise ValueError('Native tensor ordering differs: ' + layer.name)
                layer.set_weights(weights)
            output = model(x, training=False).numpy()
        np.save(directory / (method + '_output.npy'), output)
    # Compare multi-step optimizer arithmetic, including tiny gradients.
    results = {}
    for name, optimizer in [('rmsprop', keras.optimizers.legacy.RMSprop(learning_rate=.001, rho=.9, epsilon=1e-7)), ('adam', keras.optimizers.legacy.Adam(learning_rate=.0005, epsilon=1e-7))]:
        parameter = tf.Variable([2., -1.], dtype=tf.float64)
        trace = []
        for gradient in ([.2, -.5], [1e-8, -1e-9], [-.3, .8], [0., 0.]):
            optimizer.apply_gradients([(tf.constant(gradient, dtype=tf.float64), parameter)])
            trace.append(parameter.numpy().copy())
        results[name] = np.stack(trace)
    np.savez(directory / 'optimizers.npz', **results)
    (directory / 'tensorflow_version.txt').write_text(tf.__version__, encoding='utf-8')


if __name__ == '__main__':
    main()
