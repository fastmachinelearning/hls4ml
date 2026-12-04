#ifndef NNET_EXTERNAL_PARAMETERS_H_
#define NNET_EXTERNAL_PARAMETERS_H_

#include <cmath>
#include <sycl/sycl.hpp>
#include <utility>

namespace nnet {

constexpr int mode_infer = 0;
constexpr int mode_load_parameters = 1;

// Without host_access_none the compiler adds host access ports, which share an arbitrated read-write port
// with the kernel and force the memory into true dual-port mode
using external_parameter_props = decltype(sycl::ext::oneapi::experimental::properties(
    sycl::ext::oneapi::experimental::device_image_scope, sycl::ext::oneapi::experimental::host_access_none));

// The bits of a parameter value in a load word: an ac_fixed or ac_int, or the sign and exponent of a power-of-two value
template <class T> struct parameter_bits {
    static constexpr int width = T::width;
    static ac_int<width, false> get(const T &val) { return val.template slc<width>(0); }
    static T set(const ac_int<width, false> &bits) {
        T val;
        val.set_slc(0, bits);
        return val;
    }
    static T from_double(double x) { return x; }
};

template <class sign_T, class exp_T> struct parameter_bits<std::pair<sign_T, exp_T>> {
    static constexpr int width = sign_T::width + exp_T::width;
    static ac_int<width, false> get(const std::pair<sign_T, exp_T> &val) {
        ac_int<width, false> bits = 0;
        bits.set_slc(0, val.first.template slc<sign_T::width>(0));
        bits.set_slc(sign_T::width, val.second.template slc<exp_T::width>(0));
        return bits;
    }
    static std::pair<sign_T, exp_T> set(const ac_int<width, false> &bits) {
        std::pair<sign_T, exp_T> val;
        val.first.set_slc(0, bits.template slc<sign_T::width>(0));
        val.second.set_slc(0, bits.template slc<exp_T::width>(sign_T::width));
        return val;
    }
    // The sign is 1 for positive values, as in the weight headers
    static std::pair<sign_T, exp_T> from_double(double x) {
        return {x < 0 ? 0 : 1, static_cast<int>(std::log2(std::abs(x)))};
    }
};

// Must be a plain array: wrapping it in a struct makes the whole struct a single memory word
template <class T, std::size_t N>
using external_parameter_memory = sycl::ext::oneapi::experimental::device_global<T[N], external_parameter_props>;

// Stands in for the nnet::array of constant parameters. Reads come from the bank selected at run time, and load()
// fills that bank from load_pipe, one value per word in its low bits. A device_global can only be accessed from
// one kernel or task function, so reads and loads of a given parameter must happen in the same function.
template <class T, std::size_t N, class load_pipe, auto &...banks> struct external_parameter {
    using value_type = T;
    int bank;

    T operator[](std::size_t i) const {
        if constexpr (sizeof...(banks) == 1) {
            return first(i);
        } else {
            return select(i, std::make_index_sequence<sizeof...(banks)>{});
        }
    }

    void load() const {
        for (std::size_t i = 0; i < N; i++) {
            auto word = load_pipe::read();
            T val = parameter_bits<T>::set(word.template slc<parameter_bits<T>::width>(0));
            if constexpr (sizeof...(banks) == 1) {
                ((banks[i] = val), ...);
            } else {
                store(i, val, std::make_index_sequence<sizeof...(banks)>{});
            }
        }
    }

  private:
    T first(std::size_t i) const {
        T val;
        ((val = banks[i]), ...);
        return val;
    }

    template <std::size_t... I> T select(std::size_t i, std::index_sequence<I...>) const {
        T val = parameter_bits<T>::set(0);
        ((bank == I ? (void)(val = banks[i]) : void()), ...);
        return val;
    }

    template <std::size_t... I> void store(std::size_t i, T val, std::index_sequence<I...>) const {
        ((bank == I ? (void)(banks[i] = val) : void()), ...);
    }
};

// Constant parameters of a layer that also has external ones have nothing to load
template <class T> void load_parameter(const T &) {}

template <class T, std::size_t N, class load_pipe, auto &...banks>
void load_parameter(const external_parameter<T, N, load_pipe, banks...> &param) {
    param.load();
}

// Task function for a layer with external parameters in io_stream: either loads the parameters or runs the layer
template <auto layer_func, class... params_T> void external_parameter_task(int mode, params_T... params) {
    if (mode == mode_load_parameters) {
        (load_parameter(params), ...);
    } else {
        layer_func(params...);
    }
}

// In io_stream, the kernel passes the parameters from the load interface on to the task that owns them
template <class src_pipe, class dst_pipe, std::size_t N> void forward_parameters() {
    for (std::size_t i = 0; i < N; i++) {
        dst_pipe::write(src_pipe::read());
    }
}

// Host side: convert values to the parameter type and write their bits to the load interface
template <class T, std::size_t N, class load_pipe, class src_T> void write_parameters(sycl::queue &q, const src_T *src) {
    for (std::size_t i = 0; i < N; i++) {
        T val = parameter_bits<T>::from_double(src[i]);
        typename ExtractPipeType<load_pipe>::value_type word = 0;
        word.set_slc(0, parameter_bits<T>::get(val));
        load_pipe::write(q, word);
    }
}

} // namespace nnet

#endif
