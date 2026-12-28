import math

import numpy as np


def parse_data_format(input_shape, data_format='channels_last'):
    """Parses the given input shape according to the specified data format.

    This function can be used to ensure the shapes of convolutional and pooling layers is correctly parsed. If the first
    element of the given ``input_shape`` is ``None`` it is interpreted as a batch dimension and discarded.The returned tuple
    will have the channels dimension last.

    Args:
        input_shape (list or tuple): Input shape of 2D, 3D or 4D tensor with optional batch dimension of ``None``.
        data_format (str, optional): Data format type, one of ``channels_first`` or ``channels_last``. (case insensitive).
            Defaults to 'channels_last'.

    Raises:
        Exception: Raised if the data format type is unknown.

    Returns:
        tuple: The input shape (without the batch dimension) in ``channels_last`` format.
    """

    # Ignore batch size
    input_shape = input_shape[1:]

    if len(input_shape) > 4:
        raise Exception(f'Cannot parse tensor with {len(input_shape)} dimensions.')

    if data_format.lower() == 'channels_last':
        if len(input_shape) == 2:  # 1D, (n_in, n_filt)
            return (input_shape[0], input_shape[1])
        elif len(input_shape) == 3:  # 2D, (in_height, in_width, n_filt)
            return (input_shape[0], input_shape[1], input_shape[2])
        elif len(input_shape) == 4:  # 3D, (time_steps, in_height, in_width, n_filt)
            return (input_shape[0], input_shape[1], input_shape[2], input_shape[3])

    elif data_format.lower() == 'channels_first':
        if len(input_shape) == 2:  # 1D, (n_filt, n_in)
            return (input_shape[1], input_shape[0])
        elif len(input_shape) == 3:  # 2D, (n_filt, in_height, in_width)
            return (input_shape[1], input_shape[2], input_shape[0])
        elif len(input_shape) == 4:  # 3D, (time_steps, n_filt, in_height, in_width)
            return (input_shape[0], input_shape[2], input_shape[3], input_shape[1])
    else:
        raise Exception(f'Unknown data format: {data_format}')


def compute_padding_1d(pad_type, in_size, stride, filt_size):
    """Computes the amount of padding required on each side of the 1D input tensor.

    In case of ``same`` padding, this routine tries to pad evenly left and right, but if the amount of columns to be added
    is odd, it will add the extra column to the right.

    Args:
        pad_type (str): Padding type, one of ``same``, ``valid`` or ``causal`` (case insensitive).
        in_size (int): Input size.
        stride (int): Stride length.
        filt_size (int): Length of the kernel window.

    Raises:
        Exception: Raised if the padding type is unknown.

    Returns:
        tuple: Tuple containing the padded input size, left and right padding values.
    """
    if pad_type.lower() == 'same':
        n_out = int(math.ceil(float(in_size) / float(stride)))
        if in_size % stride == 0:
            pad_along_size = max(filt_size - stride, 0)
        else:
            pad_along_size = max(filt_size - (in_size % stride), 0)
        pad_left = pad_along_size // 2
        pad_right = pad_along_size - pad_left
    elif pad_type.lower() == 'valid':
        n_out = int(math.ceil(float(in_size - filt_size + 1) / float(stride)))
        pad_left = 0
        pad_right = 0
    elif pad_type.lower() == 'causal':
        n_out = int(math.ceil(float(in_size) / float(stride)))
        if in_size % stride == 0:
            pad_along_size = max(filt_size - stride, 0)
        else:
            pad_along_size = max(filt_size - (in_size % stride), 0)
        pad_left = pad_along_size
        pad_right = 0
    else:
        raise Exception(f'Unknown padding type: {pad_type}')

    return (n_out, pad_left, pad_right)


def compute_padding_2d(pad_type, in_height, in_width, stride_height, stride_width, filt_height, filt_width):
    """Computes the amount of padding required on each side of the 2D input tensor.

    In case of ``same`` padding, this routine tries to pad evenly left and right (top and bottom), but if the amount of
    columns to be added is odd, it will add the extra column to the right/bottom.

    Args:
        pad_type (str): Padding type, one of ``same`` or ``valid`` (case insensitive).
        in_height (int): The height of the input tensor.
        in_width (int): The width of the input tensor.
        stride_height (int): Stride height.
        stride_width (int): Stride width.
        filt_height (int): Height of the kernel window.
        filt_width (int): Width of the kernel window.

    Raises:
        Exception: Raised if the padding type is unknown.

    Returns:
        tuple: Tuple containing the padded input height, width, and top, bottom, left and right padding values.
    """
    if pad_type.lower() == 'same':
        # Height
        out_height = int(math.ceil(float(in_height) / float(stride_height)))
        if in_height % stride_height == 0:
            pad_along_height = max(filt_height - stride_height, 0)
        else:
            pad_along_height = max(filt_height - (in_height % stride_height), 0)
        pad_top = pad_along_height // 2
        pad_bottom = pad_along_height - pad_top
        # Width
        out_width = int(math.ceil(float(in_width) / float(stride_width)))
        if in_width % stride_width == 0:
            pad_along_width = max(filt_width - stride_width, 0)
        else:
            pad_along_width = max(filt_width - (in_width % stride_width), 0)
        pad_left = pad_along_width // 2
        pad_right = pad_along_width - pad_left
    elif pad_type.lower() == 'valid':
        out_height = int(math.ceil(float(in_height - filt_height + 1) / float(stride_height)))
        out_width = int(math.ceil(float(in_width - filt_width + 1) / float(stride_width)))

        pad_top = 0
        pad_bottom = 0
        pad_left = 0
        pad_right = 0
    else:
        raise Exception(f'Unknown padding type: {pad_type}')

    return (out_height, out_width, pad_top, pad_bottom, pad_left, pad_right)


def compute_padding_1d_pytorch(pad_type, in_size, stride, filt_size, dilation):
    """Computes the amount of padding required on each side of the 1D input tensor following pytorch conventions.

    In case of ``same`` padding, the total padding is ``dilation * (filt_size - 1)``, split evenly between left and
    right; if the total is odd, the extra column goes to the right, matching PyTorch. PyTorch only allows ``same``
    padding for stride 1.

    Args:
        pad_type (str or int): Padding type. If string, one of ``same`` or ``valid`` (case insensitive).
        in_size (int): Input size.
        stride (int): Stride length.
        filt_size (int): Length of the kernel window.
        dilation (int): Dilation factor of the kernel.

    Raises:
        Exception: Raised if the padding type is unknown.

    Returns:
        tuple: Tuple containing the padded input size, left and right padding values.
    """
    if isinstance(pad_type, str):
        if pad_type.lower() == 'same':
            if stride != 1:
                # PyTorch itself raises for padding='same' with stride != 1
                raise Exception("padding='same' is not supported for strided convolutions")
            n_out = in_size
            pad_along_size = dilation * (filt_size - 1)
            pad_left = pad_along_size // 2
            pad_right = pad_along_size - pad_left
        elif pad_type.lower() == 'valid':
            n_out = int(
                math.floor((float(in_size) - float(dilation) * (float(filt_size) - 1) - 1) / float(stride) + 1)
            )  # from https://pytorch.org/docs/stable/generated/torch.nn.Conv1d.html
            pad_left = 0
            pad_right = 0
        else:
            raise Exception(f'Unknown padding type: {pad_type}')
    else:
        if pad_type > 0:
            n_out = int(
                math.floor(
                    (float(in_size) + 2 * pad_type - float(dilation) * (float(filt_size) - 1) - 1) / float(stride) + 1
                )
            )  # from https://pytorch.org/docs/stable/generated/torch.nn.Conv1d.html
            pad_right = pad_type
            pad_left = pad_type
        else:
            n_out = int(
                math.floor((float(in_size) - float(dilation) * (float(filt_size) - 1) - 1) / float(stride) + 1)
            )  # from https://pytorch.org/docs/stable/generated/torch.nn.Conv1d.html
            pad_left = 0
            pad_right = 0

    return (n_out, pad_left, pad_right)


def compute_padding_2d_pytorch(
    pad_type, in_height, in_width, stride_height, stride_width, filt_height, filt_width, dilation_height, dilation_width
):
    """Computes the amount of padding required on each side of the 2D input tensor following pytorch conventions.

    In case of ``same`` padding, the total padding along each dimension is ``dilation * (filt_size - 1)``, split evenly
    between the two sides; if the total is odd, the extra pixel goes to the bottom/right, matching PyTorch. PyTorch only
    allows ``same`` padding for stride 1.

    Args:
        pad_type (str or tuple): Padding type. If string, one of ``same`` or ``valid`` (case insensitive).
        in_height (int): The height of the input tensor.
        in_width (int): The width of the input tensor.
        stride_height (int): Stride height.
        stride_width (int): Stride width.
        filt_height (int): Height of the kernel window.
        filt_width (int): Width of the kernel window.
        dilation_height (int): Dilation factor of the kernel along the height.
        dilation_width (int): Dilation factor of the kernel along the width.

    Raises:
        Exception: Raised if the padding type is unknown.

    Returns:
        tuple: Tuple containing the padded input height, width, and top, bottom, left and right padding values.
    """
    if isinstance(pad_type, str):
        if pad_type.lower() == 'same':
            if stride_height != 1 or stride_width != 1:
                # PyTorch itself raises for padding='same' with stride != 1
                raise Exception("padding='same' is not supported for strided convolutions")
            # Height
            out_height = in_height
            pad_along_height = dilation_height * (filt_height - 1)
            pad_top = pad_along_height // 2
            pad_bottom = pad_along_height - pad_top
            # Width
            out_width = in_width
            pad_along_width = dilation_width * (filt_width - 1)
            pad_left = pad_along_width // 2
            pad_right = pad_along_width - pad_left
        elif pad_type.lower() == 'valid':
            out_height = int(
                math.floor(float(in_height - dilation_height * (filt_height - 1) - 1) / float(stride_height) + 1)
            )
            out_width = int(math.floor(float(in_width - dilation_width * (filt_width - 1) - 1) / float(stride_width) + 1))

            pad_top = 0
            pad_bottom = 0
            pad_left = 0
            pad_right = 0
        else:
            raise Exception(f'Unknown padding type: {pad_type}')

    else:
        if pad_type[0] == 0 and pad_type[1] == 0:
            out_height = int(
                math.floor(float(in_height - dilation_height * (filt_height - 1) - 1) / float(stride_height) + 1)
            )
            out_width = int(math.floor(float(in_width - dilation_width * (filt_width - 1) - 1) / float(stride_width) + 1))

            pad_top = 0
            pad_bottom = 0
            pad_left = 0
            pad_right = 0

        else:
            # Height
            pad_height = pad_type[0]
            pad_width = pad_type[1]
            out_height = int(
                math.floor(
                    float(in_height + 2 * pad_height - dilation_height * (filt_height - 1) - 1) / float(stride_height) + 1
                )
            )
            pad_bottom = pad_height
            pad_top = pad_height
            # Width
            out_width = int(
                math.floor(float(in_width + 2 * pad_width - dilation_width * (filt_width - 1) - 1) / float(stride_width) + 1)
            )
            pad_right = pad_width
            pad_left = pad_width

    return (out_height, out_width, pad_top, pad_bottom, pad_left, pad_right)


def compute_pooling_output(in_size, stride, pool_size, pad_before, pad_after, dilation=1, ceil_mode=False):
    """Compute the output size of a pooling layer along one dimension, as defined by PyTorch and ONNX.

    Args:
        in_size (int): Input size.
        stride (int): Stride length.
        pool_size (int): Length of the pooling window.
        pad_before (int): Padding before the input.
        pad_after (int): Padding after the input.
        dilation (int, optional): Dilation factor of the window. Defaults to 1.
        ceil_mode (bool, optional): Round the output size up instead of down. Defaults to False.

    Returns:
        int: The output size.
    """
    span = in_size + pad_before + pad_after - dilation * (pool_size - 1) - 1
    if not ceil_mode:
        return span // stride + 1
    out_size = -(-span // stride) + 1
    # A window that would start in the padding after the input is dropped
    if (out_size - 1) * stride >= in_size + pad_before:
        out_size -= 1
    return out_size


def compute_conv_transpose_output(pad_type, in_size, stride, filt_size, dilation=1, output_padding=None):
    """Computes the output size of a Keras transposed convolution along one axis, and the number of positions removed
    from the start of its full output.

    The full output has ``(in_size - 1) * stride + (filt_size - 1) * dilation + 1`` positions. With ``same`` padding, the
    positions removed from the start follow TensorFlow's rule for the convolution that the transposed convolution is the
    gradient of. With ``valid`` padding nothing is removed, and the output is longer than the full output when the kernel
    is shorter than the stride.

    Args:
        pad_type (str): Padding type, one of ``same`` or ``valid`` (case insensitive).
        in_size (int): Input size.
        stride (int): Stride length.
        filt_size (int): Length of the kernel window.
        dilation (int, optional): Dilation factor of the kernel. Defaults to 1.
        output_padding (int, optional): Number of positions added to the end of the output, or ``None`` to let Keras
            choose it. Defaults to None.

    Raises:
        Exception: Raised if the padding type is unknown.

    Returns:
        tuple: Tuple containing the output size and the number of positions removed from the start of the full output.
    """

    dilated_filt_size = (filt_size - 1) * dilation + 1
    full_size = (in_size - 1) * stride + dilated_filt_size
    if pad_type.lower() == 'same':
        if output_padding is None:
            out_size = in_size * stride
        else:
            out_size = full_size - 2 * (dilated_filt_size // 2) + output_padding
        crop = max(full_size - out_size, 0) // 2
    elif pad_type.lower() == 'valid':
        if output_padding is None:
            out_size = in_size * stride + max(dilated_filt_size - stride, 0)
        else:
            out_size = full_size + output_padding
        crop = 0
    else:
        raise Exception(f'Unknown padding type: {pad_type}')

    return (out_size, crop)


def is_depthwise_conv(class_object):
    """Checks if a given convolutional layer is a depthwise convolution.

    Args:
        class_object: The convolutional layer to check.
    Returns:
        bool: True if the layer is a depthwise convolution, False otherwise.
    """
    groups = getattr(class_object, 'groups', 1)
    return (
        groups > 1
        and groups == getattr(class_object, 'in_channels', 1)
        and groups == getattr(class_object, 'out_channels', 1)
    )


class IsolatedLayerReader:
    def __init__(self, layer):
        self.layer = layer

    def get_weights_data(self, layer_name, var_name):
        assert layer_name == self.layer.name, f'Processing {self.layer.name}, but handler tried to read {layer_name}'
        for w in self.layer.weights:
            if var_name in w.name:
                return np.array(w)
        return None
