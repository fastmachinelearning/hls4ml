"""Pack parameter sets into bank images."""

import numpy as np

from hls4ml.model.external_parameters import ExternalParameterError, ExternalParameterManifest


class PackingUnsupported(Exception):
    """The parameter sets cannot be packed for this model."""


class BankImage:
    """The packed contents of one external parameter across every bank."""

    def __init__(self, parameter, per_bank, bank_stride_words=None):
        self.parameter = parameter
        self.per_bank = per_bank  # bank -> words (BRAM) or scalar codes (bundle)
        self.bank_stride_words = bank_stride_words

    @property
    def name(self):
        return self.parameter.name

    @property
    def kind(self):
        return self.parameter.interface_kind

    @property
    def data_width(self):
        return self.parameter.data_width

    @property
    def image(self):
        """The ``$readmemh`` image: banks one after another, each padded to the stride."""
        image = []
        for words in self.per_bank:
            image.extend(words)
            image.extend([0] * (self.bank_stride_words - len(words)))  # padding words are never addressed
        return image

    def write_mem(self, path):
        """Write the image as a ``$readmemh`` file: one word per line, zero-padded
        to the full logical width."""
        digits = (self.data_width + 3) // 4
        with open(path, 'w') as fh:
            for word in self.image:
                fh.write(f'{word:0{digits}x}\n')
        return path


def _next_pow2(n):
    return 1 << (n - 1).bit_length() if n > 1 else 1


def _parameters(model):
    return {(layer.name, role): var for layer in model.get_layers() for role, var in getattr(layer, 'weights', {}).items()}


def pack_banks(model, banks):
    """Pack one parameter set per bank. Returns ``{port_name: BankImage}``.

    ``model`` is the written ModelGraph the IP was built from. A bank is either a ModelGraph converted from
    another trained network with the same configuration, whose compiled-in parameters must match the IP's, or
    ``{(layer, role): tensor}`` holding the external parameters in the layout of the hls4ml layer.
    """
    if not hasattr(model, 'get_layers'):
        raise PackingUnsupported(f'pack_banks needs a ModelGraph, got {type(model).__name__}')
    if len(banks) < 1:
        raise PackingUnsupported('need at least one parameter set')

    try:
        manifest = ExternalParameterManifest.load(model.config.get_output_dir())
    except FileNotFoundError as exc:
        raise PackingUnsupported(str(exc)) from exc
    compiled = _parameters(model)
    external = {p.key: p for p in manifest}
    foreign = sorted(set(external) - set(compiled))
    if foreign:
        raise PackingUnsupported(f'manifest parameters {foreign} are not parameters of this model; wrong ModelGraph?')

    words = [_pack_bank(i, bank, external, compiled) for i, bank in enumerate(banks)]
    images = {}
    for key, parameter in external.items():
        stride = _next_pow2(parameter.depth) if parameter.interface_kind == 'bram' else parameter.n_scalars
        images[parameter.name] = BankImage(parameter, [bank[key] for bank in words], stride)
    return images


def _pack_bank(i, bank, external, compiled):
    try:
        if isinstance(bank, dict):
            missing = sorted(set(external) - set(bank))
            if missing:
                raise PackingUnsupported(f'bank {i} is missing the external parameters {missing}')
            fixed = sorted(set(bank) - set(external))
            if fixed:
                raise PackingUnsupported(f'bank {i}: {fixed} are not external parameters, they are compiled into the IP')
            return {key: parameter.pack(bank[key]) for key, parameter in external.items()}

        given = _parameters(bank)
        if set(given) != set(compiled):
            raise PackingUnsupported(f'bank {i} does not have the layers and parameters of the model the IP was built from')
        differing = [
            key for key in compiled if key not in external and not np.array_equal(given[key].data, compiled[key].data)
        ]
        if differing:
            raise PackingUnsupported(f"bank {i}: {differing} are compiled into the IP, and differ from the IP's")
        # after the backend's passes the data is in the order of the IP's memory
        return {key: parameter.pack_flat(np.ravel(given[key].data)) for key, parameter in external.items()}
    except ExternalParameterError as exc:
        raise PackingUnsupported(f'bank {i}: {exc}') from exc
