#ifndef NNET_BATCHNORM_STREAM_H_
#define NNET_BATCHNORM_STREAM_H_

#include "nnet_common.h"
#include "nnet_helpers.h"
#include "nnet_mult.h"
#include "nnet_types.h"

namespace nnet {

// ****************************************************
//       Streaming Batch Normalization
// ****************************************************
template <class data_pipe, class res_pipe, typename CONFIG_T, class scale_T = typename CONFIG_T::scale_t,
          class bias_T = typename CONFIG_T::bias_t>
void normalize_stream(scale_T scale, bias_T bias) {

    constexpr unsigned multiplier_limit = DIV_ROUNDUP(CONFIG_T::n_in, CONFIG_T::reuse_factor);
    constexpr unsigned pipeline = CONFIG_T::n_in / multiplier_limit;
    constexpr auto datasize = std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{};
    CONFIG_T::template product<typename ExtractPipeType<data_pipe>::value_type::value_type,
                               typename CONFIG_T::scale_t::value_type>::limit(multiplier_limit);

BatchNormLoop:
    [[intel::initiation_interval(pipeline)]] for (int i = 0; i < CONFIG_T::n_in / datasize; i++) {
        auto in_data = data_pipe::read();
        typename ExtractPipeType<res_pipe>::value_type out_data;

    BatchNormpack:
        #pragma unroll
        for (int j = 0; j < datasize; j++) {
            int norm_index;
            if (CONFIG_T::n_filt == -1)
                norm_index = i * datasize + j;
            else
                norm_index = j % CONFIG_T::n_filt;
            out_data[j] =
                CONFIG_T::template product<typename ExtractPipeType<data_pipe>::value_type::value_type,
                                           typename CONFIG_T::scale_t::value_type>::product(in_data[j], scale[norm_index]) +
                bias[norm_index];
        }

        res_pipe::write(out_data);
    }
}

// ****************************************************
//       Merged Batch Normalization and Quantized Tanh
// ****************************************************
template <class data_pipe, class res_pipe, typename CONFIG_T>
void normalize_binary_tanh_stream(typename CONFIG_T::threshold_t threshold, typename CONFIG_T::flip_t flip) {
    constexpr auto datasize = std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{};

BinaryNormLoop:
    [[intel::initiation_interval(1)]] for (int i = 0; i < CONFIG_T::n_in / datasize; i++) {
        auto in_data = data_pipe::read();
        nnet::array<ac_int<1, false>, CONFIG_T::n_scale_bias> out_data;

    BatchNormPack:
        #pragma unroll
        for (int j = 0; j < datasize; j++) {
            int norm_index;
            if (CONFIG_T::n_filt == -1)
                norm_index = i * datasize + j;
            else
                norm_index = j % CONFIG_T::n_filt;

            // A flipped channel (negative scale) is 1 at or below its threshold
            out_data[j] =
                (flip[norm_index] ? in_data[j] <= threshold[norm_index] : in_data[j] >= threshold[norm_index]) ? 1 : 0;
        }

        res_pipe::write(out_data);
    }
}

template <class data_pipe, class res_pipe, typename CONFIG_T>
void normalize_ternary_tanh_stream(typename CONFIG_T::threshold_hi_t threshold_hi,
                                   typename CONFIG_T::threshold_lo_t threshold_lo, typename CONFIG_T::flip_t flip) {
    constexpr auto datasize = std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{};

TernaryNormLoop:
    [[intel::initiation_interval(1)]] for (int i = 0; i < CONFIG_T::n_in / datasize; i++) {
        auto in_data = data_pipe::read();
        nnet::array<ac_int<2, true>, CONFIG_T::n_scale_bias> out_data;

    BatchNormPack:
        #pragma unroll
        for (int j = 0; j < datasize; j++) {
            int norm_index;
            if (CONFIG_T::n_filt == -1)
                norm_index = i * datasize + j;
            else
                norm_index = j % CONFIG_T::n_filt;

            // A flipped channel (negative scale) is 1 below the high threshold and -1 at or above the low one
            if (flip[norm_index] ? in_data[j] < threshold_hi[norm_index] : in_data[j] > threshold_hi[norm_index])
                out_data[j] = 1;
            else if (flip[norm_index] ? in_data[j] >= threshold_lo[norm_index] : in_data[j] <= threshold_lo[norm_index])
                out_data[j] = -1;
            else
                out_data[j] = 0;
        }

        res_pipe::write(out_data);
    }
}

} // namespace nnet

#endif
