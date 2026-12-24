import numpy as np

from hls4ml.converters.pytorch_to_hls import get_call_arg, pytorch_handler
from hls4ml.converters.utils import parse_data_format

reshape_layers = ['View']


@pytorch_handler(*reshape_layers)
def parse_reshape_layer(operation, layer_name, input_names, input_shapes, node, class_object, data_reader, config):
    assert operation == 'View'

    layer = {}
    layer['class_name'] = 'Reshape'
    layer['name'] = layer_name
    layer['inputs'] = input_names

    target_shape = [int(i) for i in node.args[1:]]
    # The first target dimension is the batch dimension; remove it before deducing a -1 entry,
    # so that a literal batch size does not enter the deduction
    target_shape = target_shape[1:]
    # View can have -1 as one as the dimensions,
    # leaving it to us to deduce it from the other dimensions and the overall size
    if -1 in target_shape:
        size = np.prod(input_shapes[0][1:])
        for i in range(0, len(target_shape)):
            if target_shape[i] == -1:
                cl = target_shape[:]
                cl.remove(-1)
                target_shape[i] = int(size / np.prod(cl))
    layer['target_shape'] = target_shape

    output_shape = input_shapes[0][:1] + layer['target_shape']

    return layer, output_shape


@pytorch_handler('squeeze')
def parse_squeeze_layer(operation, layer_name, input_names, input_shapes, node, class_object, data_reader, config):
    assert operation == 'squeeze'

    layer = {}
    layer['class_name'] = 'Reshape'
    layer['name'] = layer_name
    layer['inputs'] = input_names

    if len(node.args) > 1 or len(node.kwargs) > 0:  # 'dim' argument is specified
        squeeze_dim = node.kwargs.get('dim', None)
        if squeeze_dim is None:
            squeeze_dim = node.args[1]
        if not isinstance(squeeze_dim, (tuple, list)):
            squeeze_dim = (squeeze_dim,)
        rank = len(input_shapes[0])
        squeeze_dims = {dim % rank for dim in squeeze_dim}
        # As in PyTorch, a listed dimension is only removed if its size is 1
        output_shape = [size for i, size in enumerate(input_shapes[0]) if not (i in squeeze_dims and size == 1)]
    else:
        output_shape = [i for i in input_shapes[0] if i != 1]

    layer['target_shape'] = output_shape.copy()
    if layer['target_shape'][0] is None:
        del layer['target_shape'][0]

    return layer, output_shape


@pytorch_handler('unsqueeze')
def parse_unsqueeze_layer(operation, layer_name, input_names, input_shapes, node, class_object, data_reader, config):
    assert operation == 'unsqueeze'

    layer = {}
    layer['class_name'] = 'Reshape'
    layer['name'] = layer_name
    layer['inputs'] = input_names

    # Unlike in 'squeeze' in 'unsqueeze', dim argument must exist
    output_shape = [i for i in input_shapes[0]]
    if len(node.args) > 1:  # Specified as unsqueeze(x, n)
        squeeze_dim = node.args[1]
    else:  # Specified as unsqueeze(x, dim=n)
        squeeze_dim = node.kwargs['dim']
    if squeeze_dim < 0:
        squeeze_dim += len(output_shape) + 1
    if squeeze_dim == 0 and output_shape[0] is None:
        # The batch dimension stays first, so a new leading axis (e.g. an RNN initial state, (batch, units) ->
        # (1, batch, units)) goes right after it
        squeeze_dim = 1
    output_shape.insert(squeeze_dim, 1)

    layer['target_shape'] = output_shape.copy()
    if layer['target_shape'][0] is None:
        del layer['target_shape'][0]

    return layer, output_shape


@pytorch_handler('permute', 'transpose', 'swapaxes', 'swapdims')
def parse_permute_layer(operation, layer_name, input_names, input_shapes, node, class_object, data_reader, config):
    assert operation in ['permute', 'transpose', 'swapaxes', 'swapdims']

    layer = {}
    layer['class_name'] = 'Transpose'
    layer['name'] = layer_name
    layer['inputs'] = input_names

    ndim = len(input_shapes[0])
    if operation == 'permute':
        dims = node.args[1:] if len(node.args) > 1 else node.kwargs['dims']
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = dims[0]
        perm = [d % ndim for d in dims]
    else:
        dim0 = get_call_arg(node, 1, 'axis0' if operation == 'swapaxes' else 'dim0')
        dim1 = get_call_arg(node, 2, 'axis1' if operation == 'swapaxes' else 'dim1')
        perm = list(range(ndim))
        perm[dim0 % ndim], perm[dim1 % ndim] = perm[dim1 % ndim], perm[dim0 % ndim]

    if perm[0] != 0:
        raise NotImplementedError(f'Layer {layer_name}: {operation} that moves the batch dimension is not supported.')

    # The batch dimension is not part of the hls4ml tensor
    layer['perm'] = [d - 1 for d in perm[1:]]
    output_shape = [input_shapes[0][d] for d in perm]

    return layer, output_shape


@pytorch_handler('Flatten')
def parse_flatten_layer(operation, layer_name, input_names, input_shapes, node, class_object, data_reader, config):
    assert operation == 'Flatten'

    layer = {}
    layer['class_name'] = 'Reshape'
    layer['name'] = layer_name
    layer['inputs'] = input_names
    if node.op == 'call_module':
        start_dim = class_object.start_dim
        end_dim = class_object.end_dim
    else:
        start_dim = get_call_arg(node, 1, 'start_dim', 0)
        end_dim = get_call_arg(node, 2, 'end_dim', -1)

    if start_dim % len(input_shapes[0]) == 0:
        raise NotImplementedError(f'Layer {layer_name}: {operation} over the batch dimension is not supported.')

    if end_dim + 1 == 0 or end_dim + 1 > len(input_shapes[0]):
        end_dim = len(input_shapes[0])
    else:
        end_dim = end_dim + 1

    layer['target_shape'] = (
        input_shapes[0][0:start_dim] + [np.prod(input_shapes[0][start_dim:end_dim])] + input_shapes[0][end_dim:]
    )
    output_shape = layer['target_shape']

    return layer, output_shape


@pytorch_handler('Upsample', 'UpsamplingNearest2d', 'UpsamplingBilinear2d')
def handle_upsample(operation, layer_name, input_names, input_shapes, node, class_object, data_reader, config):
    assert operation in ['Upsample', 'UpsamplingNearest2d', 'UpsamplingBilinear2d']
    layer = {}
    layer['name'] = layer_name
    layer['inputs'] = input_names
    layer['class_name'] = 'Resize'
    layer['data_format'] = 'channels_first'

    def output_size(in_size, scale_factor, target_size, dim_name):
        """Computes one output dimension from either the scale factor or the target size."""
        if scale_factor is not None:
            return int(in_size * scale_factor)
        if target_size % in_size != 0:
            raise NotImplementedError(
                f'Layer {layer_name}: upsampling from {dim_name} {in_size} to {target_size} '
                'is not supported (the target size must be an integer multiple of the input size).'
            )
        return target_size

    scale_factor = class_object.scale_factor
    target_size = class_object.size  # set when the layer was constructed with size= instead of scale_factor=

    input_shape = parse_data_format(input_shapes[0], 'channels_first')
    if len(input_shape) == 2:
        layer['in_height'] = 1
        layer['in_width'], layer['n_chan'] = input_shape

        if isinstance(target_size, (tuple, list)):
            target_size = target_size[0]

        layer['out_height'] = 1
        layer['out_width'] = output_size(layer['in_width'], scale_factor, target_size, 'width')

        output_shape = [input_shapes[0][0], layer['n_chan'], layer['out_width']]
    elif len(input_shape) == 3:
        layer['in_height'], layer['in_width'], layer['n_chan'] = input_shape

        if isinstance(scale_factor, tuple):
            scale_height = scale_factor[0]
            scale_width = scale_factor[1]
        else:
            scale_height = scale_factor
            scale_width = scale_factor
        if isinstance(target_size, (tuple, list)):
            target_height, target_width = target_size
        else:
            target_height = target_width = target_size

        layer['out_height'] = output_size(layer['in_height'], scale_height, target_height, 'height')
        layer['out_width'] = output_size(layer['in_width'], scale_width, target_width, 'width')

        output_shape = [input_shapes[0][0], layer['n_chan'], layer['out_height'], layer['out_width']]
    else:
        raise Exception(f'Parsing "Upsample" with {len(input_shape)}-dimensional tensors is not yet supported.')

    layer['algorithm'] = class_object.mode
    layer['align_corners'] = bool(class_object.align_corners)

    return layer, output_shape


@pytorch_handler('ConstantPad2d')
def parse_constantpad2d_layer(operation, layer_name, input_names, input_shapes, node, class_object, data_reader, config):
    assert operation == 'ConstantPad2d'

    layer = {}
    layer['class_name'] = 'ZeroPadding2D'
    layer['name'] = layer_name
    layer['inputs'] = input_names

    # PyTorch padding is (left, right, top, bottom)
    padding = class_object.padding
    if isinstance(padding, int):
        pad_left = pad_right = pad_top = pad_bottom = padding
    elif isinstance(padding, (tuple, list)) and len(padding) == 4:
        pad_left, pad_right, pad_top, pad_bottom = padding
    else:
        raise Exception(f'Unsupported padding format: {padding}')

    layer['pad_left'] = pad_left
    layer['pad_right'] = pad_right
    layer['pad_top'] = pad_top
    layer['pad_bottom'] = pad_bottom

    # Only support zero padding for now
    pad_value = getattr(class_object, 'value', 0)
    if pad_value != 0:
        raise Exception('Only zero padding is supported for ConstantPad2d in hls4ml')

    # Compute output shape
    batch, channels, height, width = input_shapes[0]
    out_height = height + pad_top + pad_bottom
    out_width = width + pad_left + pad_right
    output_shape = [batch, channels, out_height, out_width]

    # Add required attributes for hls4ml
    layer['n_chan'] = channels
    layer['in_height'] = height
    layer['in_width'] = width
    layer['out_height'] = out_height
    layer['out_width'] = out_width

    layer['data_format'] = 'channels_first'  # Default data format in PyTorch

    return layer, output_shape


@pytorch_handler('ConstantPad1d')
def parse_constantpad1d_layer(operation, layer_name, input_names, input_shapes, node, class_object, data_reader, config):
    assert operation == 'ConstantPad1d'

    layer = {}
    layer['class_name'] = 'ZeroPadding1D'
    layer['name'] = layer_name
    layer['inputs'] = input_names

    # PyTorch padding is (left, right)
    padding = class_object.padding
    if isinstance(padding, int):
        pad_left = pad_right = padding
    elif isinstance(padding, (tuple, list)) and len(padding) == 2:
        pad_left, pad_right = padding
    else:
        raise Exception(f'Unsupported padding format: {padding}')

    layer['pad_left'] = pad_left
    layer['pad_right'] = pad_right

    # Only support zero padding for now
    pad_value = getattr(class_object, 'value', 0)
    if pad_value != 0:
        raise Exception('Only zero padding is supported for ConstantPad1d in hls4ml')

    # Compute output shape
    batch, channels, width = input_shapes[0]
    out_width = width + pad_left + pad_right
    output_shape = [batch, channels, out_width]

    # Add required attributes for hls4ml
    layer['n_chan'] = channels
    layer['in_width'] = width
    layer['out_width'] = out_width

    layer['data_format'] = 'channels_first'  # Default data format in PyTorch

    return layer, output_shape
