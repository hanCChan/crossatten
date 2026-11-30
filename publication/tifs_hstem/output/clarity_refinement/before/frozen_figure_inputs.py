"""Read a hash-checked, portable copy of the unchanged frozen plotting inputs."""
import hashlib
import json
from build_tables import HERE, read_inputs


def read_plot_inputs():
    source = HERE / 'figure_data/frozen_plot_inputs.json'
    if not source.exists():
        return read_inputs()
    provenance = json.loads((HERE / 'figure_data/FIGURE_DATA_PROVENANCE.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == provenance['files'][source.name]['sha256']
    content = json.loads(source.read_text(encoding='utf-8'))
    assert content['origins'] == json.loads((HERE / 'EVIDENCE_SOURCES.json').read_text(encoding='utf-8'))
    return content['values'], content['origins']
