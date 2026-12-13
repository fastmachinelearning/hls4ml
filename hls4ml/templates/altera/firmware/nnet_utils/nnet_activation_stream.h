#ifndef NNET_ACTIVATION_STREAM_H_
#define NNET_ACTIVATION_STREAM_H_

#include "nnet_activation.h"
#include "nnet_common.h"
#include "nnet_types.h"

namespace nnet {

// *************************************************
//       Linear Activation
// *************************************************
template <class data_pipe, class res_pipe, typename CONFIG_T> void linear_stream() {
LinearActLoop:
    [[intel::initiation_interval(
        1)]] for (int i = 0; i < CONFIG_T::n_in / std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; i++) {
        auto in_data = data_pipe::read();
        typename ExtractPipeType<res_pipe>::value_type out_data;

    LinearPackLoop:
        #pragma unroll
        for (int j = 0; j < std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; j++) {
            out_data[j] = in_data[j];
        }

        res_pipe::write(out_data);
    }
}

// *************************************************
//       ReLU Activation
// *************************************************
template <class data_pipe, class res_pipe, typename CONFIG_T> void relu_stream() {
ReLUActLoop:
    [[intel::initiation_interval(
        1)]] for (int i = 0; i < CONFIG_T::n_in / std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; i++) {
        auto in_data = data_pipe::read();
        typename ExtractPipeType<res_pipe>::value_type out_data;

    ReLUPackLoop:
        #pragma unroll
        for (int j = 0; j < std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; j++) {
            if (in_data[j] > 0)
                out_data[j] = in_data[j];
            else
                out_data[j] = 0;
        }

        res_pipe::write(out_data);
    }
}

// *************************************************
//       Leaky RELU Activation
// *************************************************
template <class data_pipe, class res_pipe, typename CONFIG_T> void leaky_relu_stream(typename CONFIG_T::param_t alpha) {
    constexpr unsigned multiplier_limit =
        DIV_ROUNDUP(std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{}, CONFIG_T::reuse_factor);
    constexpr unsigned pipeline = std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{} / multiplier_limit;

LeakyReLUActLoop:
    [[intel::initiation_interval(pipeline)]] for (int i = 0;
                                                  i < CONFIG_T::n_in /
                                                          std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{};
                                                  i++) {
        auto in_data = data_pipe::read();
        typename ExtractPipeType<res_pipe>::value_type out_data;

    LeakyReLUPackLoop:
        #pragma unroll
        for (int j = 0; j < std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; j++) {
            if (in_data[j] > 0)
                out_data[j] = in_data[j];
            else
                out_data[j] = alpha * in_data[j];
        }

        res_pipe::write(out_data);
    }
}

// *************************************************
//       Thresholded RELU Activation
// *************************************************
template <class data_pipe, class res_pipe, typename CONFIG_T>
void thresholded_relu_stream(typename CONFIG_T::param_t theta) {
ThresholdedReLUActLoop:
    [[intel::initiation_interval(
        1)]] for (int i = 0; i < CONFIG_T::n_in / std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; i++) {
        auto in_data = data_pipe::read();
        typename ExtractPipeType<res_pipe>::value_type out_data;

    ThresholdedReLUPackLoop:
        #pragma unroll
        for (int j = 0; j < std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; j++) {
            if (in_data[j] > theta)
                out_data[j] = in_data[j];
            else
                out_data[j] = 0;
        }

        res_pipe::write(out_data);
    }
}

// *************************************************
//       ELU Activation
// *************************************************
template <class data_pipe, class res_pipe, typename CONFIG_T> void elu_stream(typename CONFIG_T::param_t alpha) {
#include "activation_tables/elu_table.tb"

    constexpr unsigned multiplier_limit =
        DIV_ROUNDUP(std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{}, CONFIG_T::reuse_factor);
    constexpr unsigned pipeline = std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{} / multiplier_limit;

EluActLoop:
    [[intel::initiation_interval(pipeline)]] for (int i = 0;
                                                  i < CONFIG_T::n_in /
                                                          std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{};
                                                  i++) {
        auto in_data = data_pipe::read();
        typename ExtractPipeType<res_pipe>::value_type out_data;

    EluPackLoop:
        #pragma unroll
        for (int j = 0; j < std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; j++) {
            [[intel::fpga_register]] typename ExtractPipeType<data_pipe>::value_type::value_type datareg = in_data[j];
            if (datareg >= 0) {
                out_data[j] = datareg;
            } else {
                int index = (datareg * CONFIG_T::table_size / -8).to_int();
                if (index > CONFIG_T::table_size - 1)
                    index = CONFIG_T::table_size - 1;
                out_data[j] = alpha * elu_table[index];
            }
        }

        res_pipe::write(out_data);
    }
}

// *************************************************
//       SeLU Activation
// *************************************************
template <class data_pipe, class res_pipe, typename CONFIG_T> void selu_stream() {
#include "activation_tables/selu_table.tb"

SeluActLoop:
    [[intel::initiation_interval(
        1)]] for (int i = 0; i < CONFIG_T::n_in / std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; i++) {
        auto in_data = data_pipe::read();
        typename ExtractPipeType<res_pipe>::value_type out_data;

    SeluPackLoop:
        #pragma unroll
        for (int j = 0; j < std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; j++) {
            [[intel::fpga_register]] typename ExtractPipeType<data_pipe>::value_type::value_type datareg = in_data[j];
            if (datareg >= 0) {
                out_data[j] =
                    typename ExtractPipeType<data_pipe>::value_type::value_type(1.0507009873554804934193349852946) * datareg;
            } else {
                int index = (datareg * CONFIG_T::table_size / -8).to_int();
                if (index > CONFIG_T::table_size - 1)
                    index = CONFIG_T::table_size - 1;
                out_data[j] = selu_table[index];
            }
        }

        res_pipe::write(out_data);
    }
}

// *************************************************
//       PReLU Activation
// *************************************************
template <class data_pipe, class res_pipe, typename CONFIG_T> void prelu_stream(typename CONFIG_T::param_t alpha) {
    constexpr unsigned multiplier_limit =
        DIV_ROUNDUP(std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{}, CONFIG_T::reuse_factor);
    constexpr unsigned pipeline = std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{} / multiplier_limit;

PReLUActLoop:
    [[intel::initiation_interval(pipeline)]] for (int i = 0;
                                                  i < CONFIG_T::n_in /
                                                          std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{};
                                                  i++) {
        auto in_data = data_pipe::read();
        typename ExtractPipeType<res_pipe>::value_type out_data;

    PReLUPackLoop:
        #pragma unroll
        for (int j = 0; j < std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; j++) {
            if (in_data[j] > 0)
                out_data[j] = in_data[j];
            else
                out_data[j] = alpha[i * std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{} + j] * in_data[j];
        }

        res_pipe::write(out_data);
    }
}

// *************************************************
//       Softplus Activation
// *************************************************
template <class data_pipe, class res_pipe, typename CONFIG_T> void softplus_stream() {
#include "activation_tables/softplus_table.tb"

SoftplusActLoop:
    [[intel::initiation_interval(
        1)]] for (int i = 0; i < CONFIG_T::n_in / std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; i++) {
        auto in_data = data_pipe::read();
        typename ExtractPipeType<res_pipe>::value_type out_data;

    SoftplusPackLoop:
        #pragma unroll
        for (int j = 0; j < std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; j++) {
            [[intel::fpga_register]] int data_round = (in_data[j] * CONFIG_T::table_size / 16).to_int();
            [[intel::fpga_register]] int index = data_round + 8 * CONFIG_T::table_size / 16;
            if (index < 0)
                index = 0;
            else if (index > CONFIG_T::table_size - 1)
                index = CONFIG_T::table_size - 1;
            out_data[j] = softplus_table[index];
        }

        res_pipe::write(out_data);
    }
}

// *************************************************
//       Softsign Activation
// *************************************************
template <class data_pipe, class res_pipe, typename CONFIG_T> void softsign_stream() {
#include "activation_tables/softsign_table.tb"

    static const int MAX_VALUE = 8;

SoftsignActLoop:
    [[intel::initiation_interval(
        1)]] for (int i = 0; i < CONFIG_T::n_in / std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; i++) {
        auto in_data = data_pipe::read();
        typename ExtractPipeType<res_pipe>::value_type out_data;

    SoftsignPackLoop:
        #pragma unroll
        for (int j = 0; j < std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; j++) {
            [[intel::fpga_register]] typename ExtractPipeType<data_pipe>::value_type::value_type absValue;
            ;
            if (in_data[j] < 0) {
                absValue = -in_data[j];
            } else {
                absValue = in_data[j];
            }
            ac_int<16> index = (absValue * CONFIG_T::table_size / MAX_VALUE).to_int();
            if (absValue > MAX_VALUE)
                index = CONFIG_T::table_size - 1;
            if (in_data[j] < 0) {
                out_data[j] =
                    static_cast<typename ExtractPipeType<res_pipe>::value_type::value_type>(-softsign_table[index]);
            } else {
                out_data[j] = static_cast<typename ExtractPipeType<res_pipe>::value_type::value_type>(softsign_table[index]);
            }
        }

        res_pipe::write(out_data);
    }
}

// *************************************************
//       Softmax Activation
// *************************************************

template <class data_pipe, class res_pipe, typename CONFIG_T> void softmax_stable_stream() {

    using input_arr_t = typename ExtractPipeType<data_pipe>::value_type;
    using res_arr_T = typename ExtractPipeType<res_pipe>::value_type;
    constexpr unsigned input_arr_size = std::tuple_size<input_arr_t>{};
    // constexpr unsigned multiplier_limit = DIV_ROUNDUP(input_arr_size, CONFIG_T::reuse_factor);
    using input_t = typename input_arr_t::value_type;

    // constexpr unsigned pipeline = input_arr_size / multiplier_limit;

    [[intel::fpga_register]] input_t data_array[input_arr_size];
    // In causal version input_arr_size is ALWAYS equal to ctx_len
    assert(CONFIG_T::ctx_len == input_arr_size);

    [[intel::fpga_register]] bool mask[input_arr_size];
    [[intel::fpga_register]] bool next_unmask[input_arr_size];
    [[intel::fpga_register]] bool head_track[CONFIG_T::n_head];

    // Init tracker arrays
    #pragma unroll
    for (unsigned i = 0; i < input_arr_size; i++) {
        mask[i] = (CONFIG_T::ctx_len != 0) ? (i == 0) : true;  // 1,0,0,0,....
        next_unmask[i] = (CONFIG_T::ctx_len != 0) && (i == 1); // 0,1,0,0,....
    }

    #pragma unroll
    for (unsigned i = 0; i < CONFIG_T::n_head; i++)
        head_track[i] = (i == 0);

SoftmaxArrayLoop:
    for (unsigned i = 0; i < CONFIG_T::n_in / input_arr_size; i++) {

        typename ExtractPipeType<res_pipe>::value_type out_pack;

        auto in_pack = data_pipe::read();

    SoftmaxArrayPackLoop:
        #pragma unroll
        for (unsigned j = 0; j < input_arr_size; j++) {
            data_array[j] = in_pack[j];
        }

        // Find the max and compute all delta(x_i, x_max)
        Op_max<input_t> op_max;
        [[intel::fpga_register]] input_t x_max = reduce<input_t, input_arr_size, Op_max<input_t>>(data_array, op_max);

        [[intel::fpga_register]] typename CONFIG_T::inp_norm_t d_xi_xmax[input_arr_size];

        #pragma unroll
        for (unsigned j = 0; j < input_arr_size; j++) {
            d_xi_xmax[j] = x_max - data_array[j];
        }

        // Calculate all the e^x's
        [[intel::fpga_register]] typename CONFIG_T::accum_t exp_res[input_arr_size];

        #pragma unroll
        for (unsigned j = 0; j < input_arr_size; j++) {
            unsigned x = softmax_idx_from_real_val<typename CONFIG_T::inp_norm_t, CONFIG_T::exp_table_size>(d_xi_xmax[j]);
            // The maximum is exactly exp(0) = 1, which keeps it strictly above anything else in the first bucket
            // Masked (future) positions of the causal softmax contribute nothing
            exp_res[j] = mask[j] ? ((d_xi_xmax[j] == 0) ? typename CONFIG_T::exp_table_t(1) : CONFIG_T::exp_table[x])
                                 : typename CONFIG_T::exp_table_t(0);
        }

        // Explicitly sum the results with an adder tree.
        // Rounding & Saturation mode, which improve accuracy, prevent Vivado from expression balancing
        Op_add<typename CONFIG_T::accum_t> op_add;
        [[intel::fpga_register]] typename CONFIG_T::inv_inp_t exp_sum =
            reduce<typename CONFIG_T::accum_t, input_arr_size, Op_add<typename CONFIG_T::accum_t>>(exp_res, op_add);

        [[intel::fpga_register]] typename CONFIG_T::inv_table_t inv_exp_sum =
            CONFIG_T::invert_table[softmax_idx_from_real_val<typename CONFIG_T::inv_inp_t, CONFIG_T::inv_table_size>(
                exp_sum)];

    SoftmaxInvPackLoop:
        #pragma unroll
        for (unsigned j = 0; j < std::tuple_size<res_arr_T>{}; j++) {
            out_pack[j] = exp_res[j] * inv_exp_sum;
        }
        res_pipe::write(out_pack);

        if constexpr (CONFIG_T::ctx_len != 0) {
            bool head_modulo = head_track[CONFIG_T::n_head - 1];
            if (head_modulo) {
                #pragma unroll
                for (unsigned i = 0; i < input_arr_size; i++)
                    mask[i] = mask[i] | next_unmask[i];
                #pragma unroll
                for (unsigned i = input_arr_size - 1; i > 0; i--)
                    next_unmask[i] = next_unmask[i - 1];
                next_unmask[0] = false; // This is a redundant 0 check
            }

            #pragma unroll
            for (unsigned i = CONFIG_T::n_head - 1; i > 0; i--)
                head_track[i] = head_track[i - 1];
            head_track[0] = head_modulo;
        }
    }
}

template <class data_pipe, class res_pipe, typename CONFIG_T> void softmax_latency_stream() {

    using input_arr_t = typename ExtractPipeType<data_pipe>::value_type;
    using res_arr_T = typename ExtractPipeType<res_pipe>::value_type;
    constexpr unsigned input_arr_size = std::tuple_size<input_arr_t>{};
    constexpr unsigned multiplier_limit = DIV_ROUNDUP(input_arr_size, CONFIG_T::reuse_factor);
    constexpr unsigned pipeline = input_arr_size / multiplier_limit;

    // Calculate all the e^x's
    [[intel::fpga_register]]
    typename CONFIG_T::accum_t exp_res[std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{}];

SoftmaxExpLoop:
    [[intel::initiation_interval(pipeline)]] for (unsigned i = 0; i < CONFIG_T::n_in / input_arr_size; i++) {
        auto in_pack = data_pipe::read();
        typename ExtractPipeType<res_pipe>::value_type out_pack;

    SoftmaxExpPackLoop:
        #pragma unroll
        for (unsigned j = 0; j < std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{}; j++) {
            exp_res[j] =
                CONFIG_T::exp_table[softmax_idx_from_real_val<typename ExtractPipeType<data_pipe>::value_type::value_type,
                                                              CONFIG_T::exp_table_size>(in_pack[j])];
        }

        // Explicitly sum the results with an adder tree.
        // Rounding & Saturation mode, which improve accuracy, prevent Vivado from expression balancing
        Op_add<typename CONFIG_T::accum_t> op_add;
        [[intel::fpga_register]] typename CONFIG_T::inv_inp_t exp_sum =
            reduce<typename CONFIG_T::accum_t, std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{},
                   Op_add<typename CONFIG_T::accum_t>>(exp_res, op_add);

        // Multiply previously calculated exponetials with the reciprocal of the sum
        [[intel::fpga_register]] typename CONFIG_T::inv_table_t inv_exp_sum =
            CONFIG_T::invert_table[softmax_idx_from_real_val<typename CONFIG_T::inv_inp_t, CONFIG_T::inv_table_size>(
                exp_sum)];

    SoftmaxInvPackLoop:
        #pragma unroll
        for (unsigned j = 0; j < std::tuple_size<res_arr_T>{}; j++) {
            // #pragma HLS ALLOCATION instances=mul limit=multiplier_limit operation
            out_pack[j] = exp_res[j] * inv_exp_sum;
        }
        res_pipe::write(out_pack);
    }
}

template <class data_pipe, class res_pipe, typename CONFIG_T> void softmax_legacy_stream() {

    // Index into the lookup table based on data for exponentials
    [[intel::fpga_register]]
    typename CONFIG_T::accum_t exp_res[std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{}];
    [[intel::fpga_register]] typename CONFIG_T::exp_table_t exp_diff_res;
    [[intel::fpga_register]] typename ExtractPipeType<data_pipe>::value_type::value_type
        data_cache[std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{}];

SoftmaxInitLoop:
    [[intel::initiation_interval(1)]] for (unsigned s = 0;
                                           s < CONFIG_T::n_in /
                                                   std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{};
                                           s++) {
        auto in_pack = data_pipe::read();

    SoftmaxInitPackLoop:
        #pragma unroll
        for (unsigned j = 0; j < std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{}; j++) {
            data_cache[j] = in_pack[j];
            exp_res[j] = 0;
        }

    SoftmaxExpLoop:
        #pragma unroll
        for (int i = 0; i < std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{}; i++) {
        SoftmaxExpInner:
            #pragma unroll
            for (int j = 0; j < std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{}; j++) {
                if (i == j) {
                    exp_diff_res = 1;
                } else {
                    int data_round = ((data_cache[j] - data_cache[i]) * CONFIG_T::exp_table_size / 16).to_int();
                    int index = data_round + 8 * CONFIG_T::exp_table_size / 16;
                    if (index < 0)
                        index = 0;
                    if (index > CONFIG_T::exp_table_size - 1)
                        index = CONFIG_T::exp_table_size - 1;
                    exp_diff_res = CONFIG_T::exp_table[index];
                }
                exp_res[i] += exp_diff_res;
            }
        }

        typename ExtractPipeType<res_pipe>::value_type out_pack;
    SoftmaxInvPackLoop:
        #pragma unroll
        for (unsigned j = 0; j < std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; j++) {
            int exp_res_index = (exp_res[j] * CONFIG_T::inv_table_size / 64).to_int();
            if (exp_res_index < 0)
                exp_res_index = 0;
            if (exp_res_index > CONFIG_T::inv_table_size - 1)
                exp_res_index = CONFIG_T::inv_table_size - 1;
            out_pack[j] = static_cast<typename ExtractPipeType<res_pipe>::value_type::value_type>(
                CONFIG_T::invert_table[exp_res_index]);
        }

        res_pipe::write(out_pack);
    }
}

template <class data_pipe, class res_pipe, typename CONFIG_T> void softmax_argmax_stream() {
    [[intel::initiation_interval(
        1)]] for (int i = 0; i < CONFIG_T::n_in / std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; i++) {
        auto in_data = data_pipe::read();
        typename ExtractPipeType<res_pipe>::value_type out_data;

        #pragma unroll
        for (int i = 0; i < std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; i++) {
            out_data[i] = static_cast<typename ExtractPipeType<res_pipe>::value_type::value_type>(0);
        }

        [[intel::fpga_register]] typename ExtractPipeType<data_pipe>::value_type::value_type maximum = in_data[0];
        [[intel::fpga_register]] int idx = 0;

        [[intel::initiation_interval(1)]] for (int i = 1;
                                               i < std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; i++) {
            if (in_data[i] > maximum) {
                maximum = in_data[i];
                idx = i;
            }
        }

        out_data[idx] = static_cast<typename ExtractPipeType<res_pipe>::value_type::value_type>(1);
        res_pipe::write(out_data);
    }
}

template <class data_pipe, class res_pipe, typename CONFIG_T> void softmax_stream() {
    if constexpr (CONFIG_T::implementation == softmax_implementation::latency) {
        softmax_latency_stream<data_pipe, res_pipe, CONFIG_T>();
    } else if constexpr (CONFIG_T::implementation == softmax_implementation::argmax) {
        softmax_argmax_stream<data_pipe, res_pipe, CONFIG_T>();
    } else if constexpr (CONFIG_T::implementation == softmax_implementation::legacy) {
        softmax_legacy_stream<data_pipe, res_pipe, CONFIG_T>();
    } else { // Default to stable
        softmax_stable_stream<data_pipe, res_pipe, CONFIG_T>();
    }
}

// *************************************************
//       Multidimensional Softmax
// *************************************************
template <class data_pipe, class res_pipe, typename CONFIG_T> inline void softmax_multidim_stream() {

    using data_pipe_T = typename ExtractPipeType<data_pipe>::value_type;
    using data_T = typename data_pipe_T::value_type;
    using res_pipe_T = typename ExtractPipeType<res_pipe>::value_type;
    using res_T = typename res_pipe_T::value_type;
    using in_slice_arr_T = nnet::array<data_T, CONFIG_T::n_slice>;
    using out_slice_arr_T = nnet::array<res_T, CONFIG_T::n_slice>;

    using slice_config = softmax_multidim_slice_config<CONFIG_T>;

    [[intel::fpga_register]] data_pipe_T buffer_in;
    [[intel::fpga_register]] res_pipe_T buffer_out;
    [[intel::fpga_register]] in_slice_arr_T smax_slice_in;
    [[intel::fpga_register]] out_slice_arr_T smax_slice_out;

    buffer_in = data_pipe::read();

    #pragma unroll
    for (unsigned i = 0; i < CONFIG_T::n_outer; i++) {
        unsigned outer_offset = i * CONFIG_T::n_slice * CONFIG_T::n_inner;
        #pragma unroll
        for (unsigned k = 0; k < CONFIG_T::n_inner; k++) {

            // TODO: Access might be inefficient consider data rearrangement
            #pragma unroll
            for (unsigned j = 0; j < CONFIG_T::n_slice; j++) {
                unsigned idx = outer_offset + j * CONFIG_T::n_inner + k;
                smax_slice_in[j] = buffer_in[idx];
            }

            nnet::softmax<in_slice_arr_T, out_slice_arr_T, slice_config>(smax_slice_in, smax_slice_out);

            #pragma unroll
            for (unsigned j = 0; j < CONFIG_T::n_slice; j++) {
                unsigned idx = outer_offset + j * CONFIG_T::n_inner + k;
                buffer_out[idx] = smax_slice_out[j];
            }
        }
    }

    res_pipe::write(buffer_out);
}

// *************************************************
//       TanH Activation
// *************************************************
template <class data_pipe, class res_pipe, typename CONFIG_T> void dense_tanh_stream() {
#include "activation_tables/tanh_table.tb"
    static const int MAX_VALUE = 4;

    constexpr unsigned multiplier_limit =
        DIV_ROUNDUP(std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{}, CONFIG_T::reuse_factor);
    constexpr unsigned pipeline = std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{} / multiplier_limit;

TanHActLoop:
    [[intel::initiation_interval(pipeline)]] for (int i = 0;
                                                  i < CONFIG_T::n_in /
                                                          std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{};
                                                  i++) {

        auto in_data = data_pipe::read();
        typename ExtractPipeType<res_pipe>::value_type out_data;

    TanHPackLoop:
        #pragma unroll
        for (int j = 0; j < std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; j++) {
            [[intel::fpga_register]] typename ExtractPipeType<data_pipe>::value_type::value_type absoluteValue;

            if (in_data[j] < 0)
                absoluteValue = (-1) * in_data[j];
            else
                absoluteValue = in_data[j];

            [[intel::fpga_register]] int index;
            if (absoluteValue <= MAX_VALUE)
                index = (absoluteValue * (CONFIG_T::table_size / MAX_VALUE)).to_int();
            else
                index = CONFIG_T::table_size - 1;

            if (in_data[j] > 0)
                out_data[j] = tanh_table[index];
            else
                out_data[j] = -tanh_table[index];
        }

        res_pipe::write(out_data);
    }
}

// *************************************************
//       Sigmoid Activation
// *************************************************
template <class data_pipe, class res_pipe, typename CONFIG_T> void sigmoid_stream() {
#include "activation_tables/sigmoid_table.tb"
    static const int MAX_VALUE = 8;

    constexpr unsigned multiplier_limit =
        DIV_ROUNDUP(std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{}, CONFIG_T::reuse_factor);
    constexpr unsigned pipeline = std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{} / multiplier_limit;

SigmoidActLoop:
    [[intel::initiation_interval(pipeline)]] for (int i = 0;
                                                  i < CONFIG_T::n_in /
                                                          std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{};
                                                  i++) {
        auto in_data = data_pipe::read();
        typename ExtractPipeType<res_pipe>::value_type out_data;

    SigmoidPackLoop:
        #pragma unroll
        for (int j = 0; j < std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; j++) {
            [[intel::fpga_register]] typename ExtractPipeType<data_pipe>::value_type::value_type absoluteValue;

            if (in_data[j] < 0)
                absoluteValue = (-1) * in_data[j];
            else
                absoluteValue = in_data[j];

            [[intel::fpga_register]] int index;
            if (absoluteValue <= MAX_VALUE)
                index = (absoluteValue * (CONFIG_T::table_size / MAX_VALUE)).to_int();
            else
                index = CONFIG_T::table_size - 1;

            if (in_data[j] > 0)
                out_data[j] = sigmoid_table[index];
            else
                out_data[j] = 1 - sigmoid_table[index];
        }

        res_pipe::write(out_data);
    }
}

// *************************************************
//       Hard sigmoid Activation
// *************************************************
// Note - Theano and Tensorflow might have different definitions for hard sigmoid; could provide two implementations
template <class data_pipe, class res_pipe, typename CONFIG_T> void hard_sigmoid_stream() {

    constexpr unsigned multiplier_limit =
        DIV_ROUNDUP(std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{}, CONFIG_T::reuse_factor);
    constexpr unsigned pipeline = std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{} / multiplier_limit;

HardSigmoidActLoop:
    [[intel::initiation_interval(pipeline)]] for (int i = 0;
                                                  i < CONFIG_T::n_in /
                                                          std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{};
                                                  i++) {

        auto in_data = data_pipe::read();
        typename ExtractPipeType<res_pipe>::value_type out_data;

    HardSigmoidPackLoop:
        #pragma unroll
        for (int j = 0; j < std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; j++) {
            [[intel::fpga_register]] auto datareg = CONFIG_T::slope * in_data[j] + CONFIG_T::shift;
            if (datareg > 1)
                datareg = 1;
            else if (datareg < 0)
                datareg = 0;
            out_data[j] = datareg;
        }

        res_pipe::write(out_data);
    }
}

template <class data_pipe, class res_pipe, typename CONFIG_T> void hard_tanh_stream() {

    constexpr unsigned multiplier_limit =
        DIV_ROUNDUP(std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{}, CONFIG_T::reuse_factor);
    constexpr unsigned pipeline = std::tuple_size<typename ExtractPipeType<data_pipe>::value_type>{} / multiplier_limit;

HardSigmoidActLoop:
    [[intel::initiation_interval(pipeline)]] for (int i = 0;
                                                  i < CONFIG_T::n_in /
                                                          std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{};
                                                  i++) {

        auto in_data = data_pipe::read();
        typename ExtractPipeType<res_pipe>::value_type out_data;

    HardSigmoidPackLoop:
        #pragma unroll
        for (int j = 0; j < std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; j++) {
            auto sigmoid = CONFIG_T::slope * in_data[j] + CONFIG_T::shift;
            if (sigmoid > 1)
                sigmoid = 1;
            else if (sigmoid < 0)
                sigmoid = 0;
            out_data[j] = 2 * sigmoid - 1;
        }

        res_pipe::write(out_data);
    }
}

// *************************************************
//       Binary TanH Activation
// *************************************************
template <class data_pipe, class res_pipe, typename CONFIG_T> void binary_tanh_stream() {
    using cache_T = ac_int<2, true>;
BinaryTanHActLoop:
    [[intel::initiation_interval(
        1)]] for (int i = 0; i < CONFIG_T::n_in / std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; i++) {

        [[intel::fpga_register]] auto in_data = data_pipe::read();
        [[intel::fpga_register]] typename ExtractPipeType<res_pipe>::value_type out_data;

    BinaryTanHPackLoop:
        #pragma unroll
        for (int j = 0; j < std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; j++) {
            cache_T cache;

            if (in_data[j] >= 0)
                cache = 1;
            else
                cache = -1;

            out_data[j] = binary_cast<cache_T, typename ExtractPipeType<res_pipe>::value_type::value_type>(cache);
        }

        res_pipe::write(out_data);
    }
}

// *************************************************
//       Ternary TanH Activation
// *************************************************
template <class data_pipe, class res_pipe, typename CONFIG_T> void ternary_tanh_stream() {
    // As in QKeras: 1 at or above 0.5, -1 at or below -0.5
    const ac_fixed<2, 1, true> half = 0.5;
TernaryTanHActLoop:
    [[intel::initiation_interval(
        1)]] for (int i = 0; i < CONFIG_T::n_in / std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; i++) {

        [[intel::fpga_register]] auto in_data = data_pipe::read();
        [[intel::fpga_register]] typename ExtractPipeType<res_pipe>::value_type out_data;

    TernaryTanHPackLoop:
        #pragma unroll
        for (int j = 0; j < std::tuple_size<typename ExtractPipeType<res_pipe>::value_type>{}; j++) {
            if (in_data[j] >= half)
                out_data[j] = static_cast<typename ExtractPipeType<res_pipe>::value_type::value_type>(1);
            else if (in_data[j] <= -half)
                out_data[j] = static_cast<typename ExtractPipeType<res_pipe>::value_type::value_type>(-1);
            else
                out_data[j] = static_cast<typename ExtractPipeType<res_pipe>::value_type::value_type>(0);
        }

        res_pipe::write(out_data);
    }
}

} // namespace nnet

#endif
