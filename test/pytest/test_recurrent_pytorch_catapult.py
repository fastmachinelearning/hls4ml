from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from hls4ml.converters import convert_from_pytorch_model
from hls4ml.utils.config import config_from_pytorch_model

test_root_path = Path(__file__).parent

n_timesteps, n_in, n_hidden = 5, 3, 4


class InitialStateModel(nn.Module):
    def __init__(self, rnn_cls, return_sequences):
        super().__init__()
        self.rnn = rnn_cls(n_in, n_hidden, num_layers=1, batch_first=True)
        self.return_sequences = return_sequences


class GRUModel(InitialStateModel):
    def forward(self, x, h0):
        output, state = self.rnn(x, h0)
        return output if self.return_sequences else state


class LSTMModel(InitialStateModel):
    def forward(self, x, h0, c0):
        output, (state, _) = self.rnn(x, (h0, c0))
        return output if self.return_sequences else state


@pytest.mark.parametrize(
    'model_cls, rnn_cls, n_states', [(GRUModel, nn.GRU, 1), (LSTMModel, nn.LSTM, 2)], ids=['gru', 'lstm']
)
@pytest.mark.parametrize('return_sequences', [True, False], ids=['sequence', 'state'])
@pytest.mark.parametrize('static', [True, False], ids=['static', 'nonstatic'])
def test_initial_states(test_case_id, model_cls, rnn_cls, n_states, return_sequences, static):
    """The initial states have types of their own and apply to every sample, also with the static implementation."""

    torch.manual_seed(0)
    model = model_cls(rnn_cls, return_sequences)
    model.eval()

    rng = np.random.default_rng(0)
    X_input = rng.uniform(-1, 1, (20, n_timesteps, n_in)).astype(np.float32)
    states = [rng.uniform(-1, 1, (20, n_hidden)).astype(np.float32) for _ in range(n_states)]
    pytorch_prediction = model(torch.tensor(X_input), *[torch.tensor(state[None]) for state in states]).detach().numpy()

    config = config_from_pytorch_model(
        model,
        [(None, n_timesteps, n_in)] + [(None, 1, n_hidden)] * n_states,
        channels_last_conversion='off',
        transpose_outputs=False,
        granularity='name',
        default_precision='fixed<32,16>',
    )
    config['LayerName']['rnn']['Static'] = static
    for name, precision in zip(('h0', 'c0')[:n_states], ('fixed<18,4>', 'fixed<20,5>')):
        config['LayerName'][name]['Precision']['result'] = precision
    output_dir = str(test_root_path / test_case_id)

    hls_model = convert_from_pytorch_model(
        model, hls_config=config, output_dir=output_dir, backend='Catapult', io_type='io_parallel'
    )
    hls_model.compile()

    hls_prediction = np.reshape(hls_model.predict([X_input, *states]), pytorch_prediction.shape)
    np.testing.assert_allclose(hls_prediction, pytorch_prediction, rtol=0, atol=2e-2)
