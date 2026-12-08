"""Cross-framework, upstream-SciPy and gradient evidence before scientific fits."""
from audit_common import *
import importlib.util
import subprocess
import numpy as np
import torch
from torch import nn
from shen_tifs22_native import cis, Extractor, triplet_loss, triplet_indices, KerasRMSprop
from native_models import WiSigCNN, LengthVersatileCNN, length_cis, KerasAdam


def upstream(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(65066)
    directory = EXEC / 'engineering'
    directory.mkdir(parents=True, exist_ok=True)
    base = Path('D:/crossatten/.execution-s65/references')
    original = upstream(base / 'lora_official/Openset_RFFI_TIFS/dataset_preparation.py', 'tifs22_frontend')
    x = torch.randn(3, 2, 8192)
    complex_x = x[:, 0].numpy().astype(np.float64) + 1j * x[:, 1].numpy().astype(np.float64)
    expected = original.ChannelIndSpectrogram().channel_ind_spectrogram(complex_x).transpose(0, 3, 1, 2)
    observed = cis(x.cuda()).cpu().numpy()
    error = float(np.max(np.abs(observed - expected)))
    if observed.shape != (3, 1, 102, 62) or error > 5e-5:
        raise ValueError('Native TIFS22 frontend mismatch')
    original_length = upstream(base / 'length_official/utils.py', 'tifs23_frontend')
    short = x[:, :, :2048]
    z = short[:, 0].numpy().astype(np.float64) + 1j * short[:, 1].numpy().astype(np.float64)
    ref = original_length.ch_ind_spectrogram(z, 64, 0).transpose(0, 3, 1, 2)
    error_length = float(np.max(np.abs(length_cis(short.cuda()).cpu().numpy() - ref)))
    if error_length > 5e-5:
        raise ValueError('Native TIFS23 frontend mismatch')
    models = {'triplet': (Extractor(65066), torch.randn(2, 1, 102, 62)), 'length': (LengthVersatileCNN(10, 65066), torch.randn(2, 1, 64, 62)), 'wifi': (WiSigCNN(10, 65066), torch.randn(2, 2, 256))}
    for name, (model, values) in models.items():
        model.eval()
        array = values.transpose(1, 2).numpy() if name == 'wifi' else values.permute(0, 2, 3, 1).numpy()
        pack = {'x': array}
        layers = [layer for layer in model.modules() if isinstance(layer, nn.Conv2d)] + [layer for layer in model.modules() if isinstance(layer, nn.Linear)]
        for index, layer in enumerate(layers):
            pack[f'w{index}'] = layer.weight.detach().numpy().transpose(2, 3, 1, 0) if isinstance(layer, nn.Conv2d) else layer.weight.detach().numpy().T
            pack[f'b{index}'] = layer.bias.detach().numpy()
        np.savez(directory / (name + '_input.npz'), **pack)
    executable = Path('D:/crossatten/.venv-s24-parity/Scripts/python.exe')
    subprocess.run([str(executable), str(HERE / 'tensorflow_reference.py'), str(directory), str(base)], check=True, timeout=180)
    comparisons = {}
    for name, (model, values) in models.items():
        model.cuda().eval()
        with torch.inference_mode():
            output = model(values.cuda())
            if name != 'triplet':
                output = output.softmax(1)
        reference = np.load(directory / (name + '_output.npy'))
        difference = float(np.max(np.abs(output.cpu().numpy() - reference)))
        if difference > 2e-5:
            raise ValueError(f'Official {name} model differs: {difference}')
        comparisons[name] = dict(max_absolute_error=difference, parameters=sum(parameter.numel() for parameter in model.parameters()))
    optimizer_errors = {}
    with np.load(directory / 'optimizers.npz') as reference:
        for name, constructor, lr in [('rmsprop', KerasRMSprop, .001), ('adam', KerasAdam, .0005)]:
            parameter = nn.Parameter(torch.tensor([2., -1.], dtype=torch.float64))
            optimizer = constructor([parameter], lr=lr)
            trace = []
            for gradient in ([.2, -.5], [1e-8, -1e-9], [-.3, .8], [0., 0.]):
                parameter.grad = torch.tensor(gradient, dtype=torch.float64)
                optimizer.step()
                trace.append(parameter.detach().numpy().copy())
            difference = float(np.max(np.abs(np.stack(trace) - reference[name])))
            if difference > 1e-8:
                raise ValueError(f'{name} arithmetic mismatch: {difference}')
            optimizer_errors[name] = difference
    a = torch.tensor([[0., 1.], [1., 0.]], device='cuda')
    p, n = a + .1, a.flip(1)
    expected_loss = np.maximum(((a-p)**2).sum(1).cpu().numpy() - ((a-n)**2).sum(1).cpu().numpy() + .1, 0).mean()
    if abs(float(triplet_loss(a, p, n)) - expected_loss) > 1e-7:
        raise ValueError('Triplet objective mismatch')
    labels = np.repeat(np.arange(10), 4)
    anchor, positive, negative = triplet_indices(labels, np.random.default_rng(65), 128)
    assert np.all(labels[anchor] == labels[positive]) and np.all(labels[anchor] != labels[negative])
    model = models['triplet'][0].cuda().train()
    values = torch.randn(6, 1, 102, 62, device='cuda')
    loss = triplet_loss(*model(values).chunk(3))
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters()]
    assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)
    assert any(gradient.abs().sum() > 0 for gradient in gradients)
    record = dict(status='PASS', time=now(), upstream_scipy_CIS_error=error, CIS_shape=list(observed.shape), tifs23_CIS_error=error_length, tensorflow_version=(directory / 'tensorflow_version.txt').read_text(), models=comparisons, optimizer_max_errors=optimizer_errors, triplet_gradient_finite=True, sampler_class_semantics_verified=True, scientific_data_loaded=False, code_sha256={path.name:digest(path) for path in HERE.glob('*.py')})
    write(EVIDENCE / 'ENGINEERING.json', record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
