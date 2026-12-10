import std;
import fixed_point;

import ap_types.fixed_point_util;
import nnet_utils.activations;
import nnet_utils.data_format;

type FixedPoint = fixed_point::FixedPoint;
type RoundingMode = fixed_point_util::RoundingMode;
type OverflowMode = fixed_point_util::OverflowMode;
type DataFormat = data_format::DataFormat;

pub enum PoolingOperation: u1 {
    MAX = 0,
    AVERAGE = 1
}

// sum + val, cast to the type of sum. With EXACT, the type of sum holds any partial sum, so no cast is needed.
fn add_to_sum
    <ROUNDING: RoundingMode, OVERFLOW: OverflowMode, EXACT: bool,
    IN_NB: u32, IN_BE: s32, NB: u32, BE: s32>
(val: FixedPoint<IN_NB, IN_BE>, sum: FixedPoint<NB, BE>) -> FixedPoint<NB, BE> {
    if EXACT {
        fixed_point_util::add_already_widened(val, sum)
    } else {
        fixed_point_util::resize<NB, BE, ROUNDING, OVERFLOW>(fixed_point::add(val, sum))
    }
}

// sum / n with n <= MAX_N, rounded toward zero as in the C++ reference (`y /= length`)
fn divide
    <MAX_N: u32, NB: u32, BE: s32,
    DIV_NB: u32 = {std::max(NB, std::clog2(MAX_N + u32:1) + u32:1)}>
(sum: FixedPoint<NB, BE>, n: u32) -> FixedPoint<NB, BE> {
    let quotient = (sum.significand as sN[DIV_NB]) / (n as sN[DIV_NB]);
    fixed_point::make_fixed_point<BE>(quotient as sN[NB])
}

pub fn pooling_1d
    <OUT_NB: u32, OUT_BE: s32,
    ROUNDING: RoundingMode,
    OVERFLOW: OverflowMode,
    ACCUM_NB: u32, ACCUM_BE: s32,
    ACCUM_ROUNDING: RoundingMode, ACCUM_OVERFLOW: OverflowMode,
    POOLING_OP: PoolingOperation,
    // Pool
    POOL_SIZE: u32,
    STRIDE: u32,
    PAD_LEFT: u32, PAD_RIGHT: u32,
    COUNT_PAD: bool,
    DATA_FORMAT: DataFormat,
    // Input
    IN_NB: u32, IN_BE: s32,
    IN_DIM_0: u32, IN_DIM_1: u32,
    // Derived input dims
    IN_SIZE: u32 = {data_format::to_size_chans(IN_DIM_0, IN_DIM_1, DATA_FORMAT)[0]},
    IN_CHANNELS: u32 = {data_format::to_size_chans(IN_DIM_0, IN_DIM_1, DATA_FORMAT)[1]},
    // Output size
    OUT_SIZE: u32 = {((IN_SIZE + PAD_LEFT + PAD_RIGHT - POOL_SIZE) / STRIDE) + 1},
    // Output dims
    OUT_DIM_0: u32 = {data_format::from_size_chans(OUT_SIZE, IN_CHANNELS, DATA_FORMAT)[0]},
    OUT_DIM_1: u32 = {data_format::from_size_chans(OUT_SIZE, IN_CHANNELS, DATA_FORMAT)[1]},
    // Precision of an exact sum over the pool (AVERAGE only)
    SUM_NB: u32 = {IN_NB + std::clog2(POOL_SIZE)},
    SUM_BE: s32 = {IN_BE},
    >
(
    x: FixedPoint<IN_NB, IN_BE>[IN_DIM_1][IN_DIM_0]
)
-> FixedPoint<OUT_NB, OUT_BE>[OUT_DIM_1][OUT_DIM_0] {
    // ACCUM_T holds any partial sum exactly. The top bit must be above SUM's: SAT_SYM changes the minimum value
    const ACCUM_IS_EXACT = ACCUM_BE <= SUM_BE && (ACCUM_NB as s32) + ACCUM_BE > (SUM_NB as s32) + SUM_BE;

    for (out_i_0, out_2d) in 0..OUT_DIM_0 {
        let out_1d = for (out_i_1, out_1d) in 0..OUT_DIM_1 {

            let ij = data_format::to_size_chans(out_i_0, out_i_1, DATA_FORMAT);
            let out_pos = ij[0];
            let ch_idx = ij[1];

            let in_pos: s32 = ((out_pos as s32) * (STRIDE as s32)) - (PAD_LEFT as s32);

            // As in the C++ reference, MAX compares the inputs and casts the result to ACCUM_T,
            // AVERAGE adds each input to an ACCUM_T sum
            let (max_val, sum, num_elements) = for (k, (max_val, sum, num_elements)) in 0..POOL_SIZE {
                let ii = in_pos + (k as s32);

                if ii < s32:0 || ii >= IN_SIZE as s32 {
                    if COUNT_PAD {
                        (max_val, sum, num_elements + u32:1)
                    } else {
                        // Padding elements are ignored
                        (max_val, sum, num_elements)
                    }
                } else {
                    let ii = ii as u32;
                    let val = match DATA_FORMAT {
                        DataFormat::CHANNELS_LAST  => x[ii][ch_idx],
                        DataFormat::CHANNELS_FIRST => x[ch_idx][ii]
                    };
                    let (max_val, sum) = match POOLING_OP {
                        PoolingOperation::MAX => (fixed_point_util::max(max_val, val), sum),
                        PoolingOperation::AVERAGE =>
                            (max_val, add_to_sum<ACCUM_ROUNDING, ACCUM_OVERFLOW, ACCUM_IS_EXACT>(val, sum))
                    };
                    (max_val, sum, num_elements + u32:1)
                }
            }((fixed_point_util::min_value<IN_NB, IN_BE>(), zero!<FixedPoint<ACCUM_NB, ACCUM_BE>>(), u32:0));

            // TODO is it valid case?
            // assert_fmt!(num_elements > 0, "pooling_1d_zero_elements");

            let pool_result = match POOLING_OP {
                PoolingOperation::MAX => fixed_point_util::resize<OUT_NB, OUT_BE, ROUNDING, OVERFLOW>(
                    fixed_point_util::resize<ACCUM_NB, ACCUM_BE, ACCUM_ROUNDING, ACCUM_OVERFLOW>(max_val)
                ),
                PoolingOperation::AVERAGE => fixed_point_util::resize<OUT_NB, OUT_BE, ROUNDING, OVERFLOW>(
                    divide<POOL_SIZE>(sum, num_elements)
                )
            };
            update(out_1d, out_i_1, pool_result)
        }(zero!<FixedPoint<OUT_NB, OUT_BE>[OUT_DIM_1]>());

        update(out_2d, out_i_0, out_1d)

    }(zero!<FixedPoint<OUT_NB, OUT_BE>[OUT_DIM_1][OUT_DIM_0]>())
}

pub fn pooling_2d
    <OUT_NB: u32, OUT_BE: s32,
    ROUNDING: RoundingMode,
    OVERFLOW: OverflowMode,
    ACCUM_NB: u32, ACCUM_BE: s32,
    ACCUM_ROUNDING: RoundingMode, ACCUM_OVERFLOW: OverflowMode,
    POOLING_OP: PoolingOperation,
    // Pool
    POOL_HEIGHT: u32, POOL_WIDTH: u32,
    STRIDE_HEIGHT: u32, STRIDE_WIDTH: u32,
    PAD_TOP: u32, PAD_BOTTOM: u32,
    PAD_LEFT: u32, PAD_RIGHT: u32,
    COUNT_PAD: bool,
    DATA_FORMAT: DataFormat,
    // Input
    IN_NB: u32, IN_BE: s32,
    IN_DIM_0: u32, IN_DIM_1: u32, IN_DIM_2: u32,
    // Derived input dims
    IN_HEIGHT: u32 = {data_format::to_height_width_chans(IN_DIM_0, IN_DIM_1, IN_DIM_2, DATA_FORMAT)[0]},
    IN_WIDTH: u32 = {data_format::to_height_width_chans(IN_DIM_0, IN_DIM_1, IN_DIM_2, DATA_FORMAT)[1]},
    IN_CHANNELS: u32 = {data_format::to_height_width_chans(IN_DIM_0, IN_DIM_1, IN_DIM_2, DATA_FORMAT)[2]},
    // Output size
    OUT_HEIGHT: u32 = {((IN_HEIGHT + PAD_TOP + PAD_BOTTOM - POOL_HEIGHT) / STRIDE_HEIGHT) + 1},
    OUT_WIDTH: u32 = {((IN_WIDTH + PAD_LEFT + PAD_RIGHT - POOL_WIDTH) / STRIDE_WIDTH) + 1},
    // Output dims
    OUT_DIM_0: u32 = {data_format::from_height_width_chans(OUT_HEIGHT, OUT_WIDTH, IN_CHANNELS, DATA_FORMAT)[0]},
    OUT_DIM_1: u32 = {data_format::from_height_width_chans(OUT_HEIGHT, OUT_WIDTH, IN_CHANNELS, DATA_FORMAT)[1]},
    OUT_DIM_2: u32 = {data_format::from_height_width_chans(OUT_HEIGHT, OUT_WIDTH, IN_CHANNELS, DATA_FORMAT)[2]},
    // Precision of an exact sum over the pool (AVERAGE only)
    SUM_NB: u32 = {IN_NB + std::clog2(POOL_HEIGHT * POOL_WIDTH)},
    SUM_BE: s32 = {IN_BE},
    >
(
    x: FixedPoint<IN_NB, IN_BE>[IN_DIM_2][IN_DIM_1][IN_DIM_0]
)
-> FixedPoint<OUT_NB, OUT_BE>[OUT_DIM_2][OUT_DIM_1][OUT_DIM_0] {
    // ACCUM_T holds any partial sum exactly. The top bit must be above SUM's: SAT_SYM changes the minimum value
    const ACCUM_IS_EXACT = ACCUM_BE <= SUM_BE && (ACCUM_NB as s32) + ACCUM_BE > (SUM_NB as s32) + SUM_BE;

    for (out_i_0, out_3d) in 0..OUT_DIM_0 {
        let out_2d = for (out_i_1, out_2d) in 0..OUT_DIM_1 {
            let out_1d = for (out_i_2, out_1d) in 0..OUT_DIM_2 {

                let ijc = data_format::to_height_width_chans(out_i_0, out_i_1, out_i_2, DATA_FORMAT);
                let out_i = ijc[0];
                let out_j = ijc[1];
                let ch_idx = ijc[2];

                let in_i: s32 = ((out_i as s32) * (STRIDE_HEIGHT as s32)) - (PAD_TOP as s32) ;
                let in_j: s32 = ((out_j as s32) * (STRIDE_WIDTH as s32)) - (PAD_LEFT as s32);

                // As in the C++ reference, MAX compares the inputs and casts the result to ACCUM_T,
                // AVERAGE adds each input to an ACCUM_T sum
                let (max_val, sum, num_elements) = for (di, (max_val, sum, num_elements)) in 0..POOL_HEIGHT {
                    for (dj, (max_val, sum, num_elements)) in 0..POOL_WIDTH {
                        let ii = in_i + (di as s32);
                        let jj = in_j + (dj as s32);

                        if ii < s32:0 || ii >= IN_HEIGHT as s32 || jj < s32:0 || jj >= IN_WIDTH as s32 {
                            if COUNT_PAD {
                                (max_val, sum, num_elements + u32:1)
                            } else {
                                // Padding elements are ignored
                                (max_val, sum, num_elements)
                            }
                        } else {
                            let ii = ii as u32;
                            let jj = jj as u32;
                            let val = match DATA_FORMAT {
                                DataFormat::CHANNELS_LAST  => x[ii][jj][ch_idx],
                                DataFormat::CHANNELS_FIRST => x[ch_idx][ii][jj]
                            };
                            let (max_val, sum) = match POOLING_OP {
                                PoolingOperation::MAX => (fixed_point_util::max(max_val, val), sum),
                                PoolingOperation::AVERAGE =>
                                    (max_val, add_to_sum<ACCUM_ROUNDING, ACCUM_OVERFLOW, ACCUM_IS_EXACT>(val, sum))
                            };
                            (max_val, sum, num_elements + u32:1)
                        }
                    }((max_val, sum, num_elements))
                }((fixed_point_util::min_value<IN_NB, IN_BE>(), zero!<FixedPoint<ACCUM_NB, ACCUM_BE>>(), u32:0));

                // TODO is it valid case?
                // assert_fmt!(num_elements > 0, "pooling2d_zero_elements");
                let pool_result = match POOLING_OP {
                    PoolingOperation::MAX => fixed_point_util::resize<OUT_NB, OUT_BE, ROUNDING, OVERFLOW>(
                        fixed_point_util::resize<ACCUM_NB, ACCUM_BE, ACCUM_ROUNDING, ACCUM_OVERFLOW>(max_val)
                    ),
                    PoolingOperation::AVERAGE => fixed_point_util::resize<OUT_NB, OUT_BE, ROUNDING, OVERFLOW>(
                        divide<{POOL_HEIGHT * POOL_WIDTH}>(sum, num_elements)
                    )
                };
                update(out_1d, out_i_2, pool_result)
            }(zero!<FixedPoint<OUT_NB, OUT_BE>[OUT_DIM_2]>());

            update(out_2d, out_i_1, out_1d)
        }(zero!<FixedPoint<OUT_NB, OUT_BE>[OUT_DIM_2][OUT_DIM_1]>());

        update(out_3d, out_i_0, out_2d)
    }(zero!<FixedPoint<OUT_NB, OUT_BE>[OUT_DIM_2][OUT_DIM_1][OUT_DIM_0]>())
}

pub fn global_pooling_1d<
    OUT_NB: u32, OUT_BE: s32,
    ROUNDING: RoundingMode,
    OVERFLOW: OverflowMode,
    ACCUM_NB: u32, ACCUM_BE: s32,
    ACCUM_ROUNDING: RoundingMode, ACCUM_OVERFLOW: OverflowMode,
    POOLING_OP: PoolingOperation,
    DATA_FORMAT: DataFormat,
    // Input
    IN_NB: u32, IN_BE: s32,
    IN_DIM_0: u32, IN_DIM_1: u32,
    // Derived input dims
    IN_SIZE: u32 = {data_format::to_size_chans(IN_DIM_0, IN_DIM_1, DATA_FORMAT)[0]},
    IN_CHANNELS: u32 = {data_format::to_size_chans(IN_DIM_0, IN_DIM_1, DATA_FORMAT)[1]},
    // For global pooling, pool size is equal to input size
    POOL_SIZE: u32 = {IN_SIZE},
    STRIDE: u32 = {1},
    PAD_LEFT: u32 = {0}, PAD_RIGHT: u32 = {0},
    COUNT_PAD: bool = {false},
>
(x: FixedPoint<IN_NB, IN_BE>[IN_DIM_1][IN_DIM_0])
-> FixedPoint<OUT_NB, OUT_BE>[IN_CHANNELS] {
    let res_2d = pooling_1d<OUT_NB, OUT_BE, ROUNDING, OVERFLOW, ACCUM_NB, ACCUM_BE, ACCUM_ROUNDING, ACCUM_OVERFLOW, POOLING_OP, POOL_SIZE, STRIDE, PAD_LEFT, PAD_RIGHT, COUNT_PAD, DATA_FORMAT>(x);
    fixed_point_util::flatten_2d(res_2d)
}

pub fn global_pooling_2d<
    OUT_NB: u32, OUT_BE: s32,
    ROUNDING: RoundingMode,
    OVERFLOW: OverflowMode,
    ACCUM_NB: u32, ACCUM_BE: s32,
    ACCUM_ROUNDING: RoundingMode, ACCUM_OVERFLOW: OverflowMode,
    POOLING_OP: PoolingOperation,
    DATA_FORMAT: DataFormat,
    // Input
    IN_NB: u32, IN_BE: s32,
    IN_DIM_0: u32, IN_DIM_1: u32, IN_DIM_2: u32,
    // Derived input dims
    IN_HEIGHT: u32 = {data_format::to_height_width_chans(IN_DIM_0, IN_DIM_1, IN_DIM_2, DATA_FORMAT)[0]},
    IN_WIDTH: u32 = {data_format::to_height_width_chans(IN_DIM_0, IN_DIM_1, IN_DIM_2, DATA_FORMAT)[1]},
    IN_CHANNELS: u32 = {data_format::to_height_width_chans(IN_DIM_0, IN_DIM_1, IN_DIM_2, DATA_FORMAT)[2]},
    // For global pooling, pool size is equal to input size
    POOL_HEIGHT: u32 = {IN_HEIGHT},
    POOL_WIDTH: u32 = {IN_WIDTH},
    STRIDE_HEIGHT: u32 = {1},
    STRIDE_WIDTH: u32 = {1},
    PAD_TOP: u32 = {0}, PAD_BOTTOM: u32 = {0},
    PAD_LEFT: u32 = {0}, PAD_RIGHT: u32 = {0},
    COUNT_PAD: bool = {false},
>
(x: FixedPoint<IN_NB, IN_BE>[IN_DIM_2][IN_DIM_1][IN_DIM_0])
-> FixedPoint<OUT_NB, OUT_BE>[IN_CHANNELS] {
    let res_3d = pooling_2d<OUT_NB, OUT_BE, ROUNDING, OVERFLOW, ACCUM_NB, ACCUM_BE, ACCUM_ROUNDING, ACCUM_OVERFLOW, POOLING_OP, POOL_HEIGHT, POOL_WIDTH, STRIDE_HEIGHT, STRIDE_WIDTH, PAD_TOP, PAD_BOTTOM, PAD_LEFT, PAD_RIGHT, COUNT_PAD, DATA_FORMAT>(x);
    fixed_point_util::flatten_3d(res_3d)
}

// Global pooling with the natural (exact) accumulator; pool size is the whole input.
pub fn global_pooling_1d_default
    <POOLING_OP: PoolingOperation,
    DATA_FORMAT: DataFormat,
    // Input
    IN_NB: u32, IN_BE: s32,
    IN_DIM_0: u32, IN_DIM_1: u32,
    // Defaults
    OUT_NB: u32 = {IN_NB}, OUT_BE: s32 = {IN_BE},
    ROUNDING: RoundingMode = {RoundingMode::TRN},
    OVERFLOW: OverflowMode = {OverflowMode::WRAP},
    // Derived input dims
    IN_SIZE: u32 = {data_format::to_size_chans(IN_DIM_0, IN_DIM_1, DATA_FORMAT)[0]},
    IN_CHANNELS: u32 = {data_format::to_size_chans(IN_DIM_0, IN_DIM_1, DATA_FORMAT)[1]},
    ACCUM_NB: u32 = {match POOLING_OP {
        PoolingOperation::MAX => IN_NB,
        PoolingOperation::AVERAGE => IN_NB + std::clog2(IN_SIZE)
    }},
    ACCUM_BE: s32 = {IN_BE},
    >
(
    x: FixedPoint<IN_NB, IN_BE>[IN_DIM_1][IN_DIM_0]
)
-> FixedPoint<OUT_NB, OUT_BE>[IN_CHANNELS] {
    global_pooling_1d<
        OUT_NB, OUT_BE, ROUNDING, OVERFLOW,
        ACCUM_NB, ACCUM_BE, ROUNDING, OVERFLOW,
        POOLING_OP, DATA_FORMAT
    >(x)
}

pub fn global_pooling_2d_default
    <POOLING_OP: PoolingOperation,
    DATA_FORMAT: DataFormat,
    // Input
    IN_NB: u32, IN_BE: s32,
    IN_DIM_0: u32, IN_DIM_1: u32, IN_DIM_2: u32,
    // Defaults
    OUT_NB: u32 = {IN_NB}, OUT_BE: s32 = {IN_BE},
    ROUNDING: RoundingMode = {RoundingMode::TRN},
    OVERFLOW: OverflowMode = {OverflowMode::WRAP},
    // Derived input dims
    IN_HEIGHT: u32 = {data_format::to_height_width_chans(IN_DIM_0, IN_DIM_1, IN_DIM_2, DATA_FORMAT)[0]},
    IN_WIDTH: u32 = {data_format::to_height_width_chans(IN_DIM_0, IN_DIM_1, IN_DIM_2, DATA_FORMAT)[1]},
    IN_CHANNELS: u32 = {data_format::to_height_width_chans(IN_DIM_0, IN_DIM_1, IN_DIM_2, DATA_FORMAT)[2]},
    ACCUM_NB: u32 = {match POOLING_OP {
        PoolingOperation::MAX => IN_NB,
        PoolingOperation::AVERAGE => IN_NB + std::clog2(IN_HEIGHT * IN_WIDTH)
    }},
    ACCUM_BE: s32 = {IN_BE},
    >
(
    x: FixedPoint<IN_NB, IN_BE>[IN_DIM_2][IN_DIM_1][IN_DIM_0]
)
-> FixedPoint<OUT_NB, OUT_BE>[IN_CHANNELS] {
    global_pooling_2d<
        OUT_NB, OUT_BE, ROUNDING, OVERFLOW,
        ACCUM_NB, ACCUM_BE, ROUNDING, OVERFLOW,
        POOLING_OP, DATA_FORMAT
    >(x)
}

// Testing

// Test constant input for 1D and 2D

fn test_pooling_const_case<
    POOLING_OP: PoolingOperation,
    DATA_FORMAT: DataFormat,
    COUNT_PAD: bool,
    IN_HEIGHT: u32,
    IN_WIDTH: u32,
    IN_CHANNELS: u32,
    POOL_HEIGHT: u32,
    POOL_WIDTH: u32,
    STRIDE_HEIGHT: u32,
    STRIDE_WIDTH: u32,
    PAD_TOP: u32, PAD_BOTTOM: u32,
    PAD_LEFT: u32, PAD_RIGHT: u32,
    // Input
    NB: u32, BE: s32,
    // 2d
    IN_2D_DIM_0: u32 = {data_format::from_height_width_chans(IN_HEIGHT, IN_WIDTH, IN_CHANNELS, DATA_FORMAT)[0]},
    IN_2D_DIM_1: u32 = {data_format::from_height_width_chans(IN_HEIGHT, IN_WIDTH, IN_CHANNELS, DATA_FORMAT)[1]},
    IN_2D_DIM_2: u32 = {data_format::from_height_width_chans(IN_HEIGHT, IN_WIDTH, IN_CHANNELS, DATA_FORMAT)[2]},
    // 1d
    IN_SIZE: u32 = {IN_HEIGHT},
    IN_1D_DIM_0: u32 = {data_format::from_size_chans(IN_SIZE, IN_CHANNELS, DATA_FORMAT)[0]},
    IN_1D_DIM_1: u32 = {data_format::from_size_chans(IN_SIZE, IN_CHANNELS, DATA_FORMAT)[1]},
    // Output 2d
    OUT_HEIGHT: u32 = {((IN_HEIGHT + PAD_TOP + PAD_BOTTOM - POOL_HEIGHT) / STRIDE_HEIGHT) + 1},
    OUT_WIDTH: u32 = {((IN_WIDTH + PAD_LEFT + PAD_RIGHT - POOL_WIDTH) / STRIDE_WIDTH) + 1},
    OUT_2D_DIM_0: u32 = {data_format::from_height_width_chans(OUT_HEIGHT, OUT_WIDTH, IN_CHANNELS, DATA_FORMAT)[0]},
    OUT_2D_DIM_1: u32 = {data_format::from_height_width_chans(OUT_HEIGHT, OUT_WIDTH, IN_CHANNELS, DATA_FORMAT)[1]},
    OUT_2D_DIM_2: u32 = {data_format::from_height_width_chans(OUT_HEIGHT, OUT_WIDTH, IN_CHANNELS, DATA_FORMAT)[2]},
    // Output 1d
    OUT_SIZE: u32 = {OUT_HEIGHT},
    OUT_1D_DIM_0: u32 = {data_format::from_size_chans(OUT_SIZE, IN_CHANNELS, DATA_FORMAT)[0]},
    OUT_1D_DIM_1: u32 = {data_format::from_size_chans(OUT_SIZE, IN_CHANNELS, DATA_FORMAT)[1]},
    // Natural accumulator: exact for both ops
    ACCUM_NB_1D: u32 = {match POOLING_OP {
        PoolingOperation::MAX => NB,
        PoolingOperation::AVERAGE => NB + std::clog2(POOL_HEIGHT)
    }},
    ACCUM_NB_2D: u32 = {match POOLING_OP {
        PoolingOperation::MAX => NB,
        PoolingOperation::AVERAGE => NB + std::clog2(POOL_HEIGHT * POOL_WIDTH)
    }},
>(value: FixedPoint<NB, BE>) {
    let R = RoundingMode::TRN;
    let O = OverflowMode::WRAP;

    let input_for_1d = fixed_point_util::const_array_2d<IN_1D_DIM_0, IN_1D_DIM_1>(value);
    let expected_1d = fixed_point_util::const_array_2d<OUT_1D_DIM_0, OUT_1D_DIM_1>(value);

    let input_for_2d = fixed_point_util::const_array_3d<IN_2D_DIM_0, IN_2D_DIM_1, IN_2D_DIM_2>(value);
    let expected_2d = fixed_point_util::const_array_3d<OUT_2D_DIM_0, OUT_2D_DIM_1, OUT_2D_DIM_2>(value);
    let expected_global = fixed_point_util::const_array_1d<IN_CHANNELS>(value);

    let pooling_1d_result = pooling_1d<
        NB, BE, R, O,
        ACCUM_NB_1D, BE, R, O,
        POOLING_OP,
        POOL_HEIGHT,
        STRIDE_HEIGHT, PAD_TOP, PAD_BOTTOM,
        COUNT_PAD,
        DATA_FORMAT
        >(input_for_1d);
    let pooling_2d_result = pooling_2d<
        NB, BE, R, O,
        ACCUM_NB_2D, BE, R, O,
        POOLING_OP,
        POOL_HEIGHT, POOL_WIDTH,
        STRIDE_HEIGHT, STRIDE_WIDTH,
        PAD_TOP, PAD_BOTTOM,
        PAD_LEFT, PAD_RIGHT,
        COUNT_PAD,
        DATA_FORMAT
        >(input_for_2d);

    if (COUNT_PAD == false ||
        POOLING_OP == PoolingOperation::MAX ||
        (PAD_TOP + PAD_BOTTOM + PAD_LEFT + PAD_RIGHT == 0) ||
        value == zero!<FixedPoint<NB, BE>>()
    ){
        assert_eq(expected_1d, pooling_1d_result);
        assert_eq(expected_2d, pooling_2d_result);
    }
    else{
        // TODO check element values instead of skipping the test
        trace_fmt!("test_pooling_const_case: skip because output array will not be constant: COUNT_PAD={}, POOLING_OP={}, PAD_TOP={}, PAD_BOTTOM={}, PAD_LEFT={}, PAD_RIGHT={}, value={}",
            COUNT_PAD, POOLING_OP, PAD_TOP, PAD_BOTTOM, PAD_LEFT, PAD_RIGHT, value);
    };

    let global_pooling_1d_result = global_pooling_1d_default<POOLING_OP, DATA_FORMAT>(input_for_1d);
    let global_pooling_2d_result = global_pooling_2d_default<POOLING_OP, DATA_FORMAT>(input_for_2d);
    assert_eq(expected_global, global_pooling_1d_result);
    assert_eq(expected_global, global_pooling_2d_result);
}

fn test_pooling_const_cases<
    IN_HEIGHT: u32,
    IN_WIDTH: u32,
    IN_CHANNELS: u32,
    POOL_HEIGHT: u32,
    POOL_WIDTH: u32,
    STRIDE_HEIGHT: u32,
    STRIDE_WIDTH: u32,
    PAD_TOP: u32,
    PAD_BOTTOM: u32,
    PAD_LEFT: u32,
    PAD_RIGHT: u32,
    // Input
    NB: u32, BE: s32,
>(value: FixedPoint<NB, BE>) {
    let POOLING_OP = PoolingOperation::MAX;
    let DATA_FORMAT = DataFormat::CHANNELS_LAST;
    let COUNT_PAD = false;
    test_pooling_const_case<POOLING_OP, DATA_FORMAT, COUNT_PAD, IN_HEIGHT, IN_WIDTH, IN_CHANNELS, POOL_HEIGHT, POOL_WIDTH, STRIDE_HEIGHT, STRIDE_WIDTH, PAD_TOP, PAD_BOTTOM, PAD_LEFT, PAD_RIGHT>(value);
    let COUNT_PAD = true;
    test_pooling_const_case<POOLING_OP, DATA_FORMAT, COUNT_PAD, IN_HEIGHT, IN_WIDTH, IN_CHANNELS, POOL_HEIGHT, POOL_WIDTH, STRIDE_HEIGHT, STRIDE_WIDTH, PAD_TOP, PAD_BOTTOM, PAD_LEFT, PAD_RIGHT>(value);

    let DATA_FORMAT = DataFormat::CHANNELS_FIRST;
    let COUNT_PAD = false;
    test_pooling_const_case<POOLING_OP, DATA_FORMAT, COUNT_PAD, IN_HEIGHT, IN_WIDTH, IN_CHANNELS, POOL_HEIGHT, POOL_WIDTH, STRIDE_HEIGHT, STRIDE_WIDTH, PAD_TOP, PAD_BOTTOM, PAD_LEFT, PAD_RIGHT>(value);
    let COUNT_PAD = true;
    test_pooling_const_case<POOLING_OP, DATA_FORMAT, COUNT_PAD, IN_HEIGHT, IN_WIDTH, IN_CHANNELS, POOL_HEIGHT, POOL_WIDTH, STRIDE_HEIGHT, STRIDE_WIDTH, PAD_TOP, PAD_BOTTOM, PAD_LEFT, PAD_RIGHT>(value);

    let POOLING_OP = PoolingOperation::AVERAGE;
    let DATA_FORMAT = DataFormat::CHANNELS_LAST;
    let COUNT_PAD = false;
    test_pooling_const_case<POOLING_OP, DATA_FORMAT, COUNT_PAD, IN_HEIGHT, IN_WIDTH, IN_CHANNELS, POOL_HEIGHT, POOL_WIDTH, STRIDE_HEIGHT, STRIDE_WIDTH, PAD_TOP, PAD_BOTTOM, PAD_LEFT, PAD_RIGHT>(value);
    let COUNT_PAD = true;
    test_pooling_const_case<POOLING_OP, DATA_FORMAT, COUNT_PAD, IN_HEIGHT, IN_WIDTH, IN_CHANNELS, POOL_HEIGHT, POOL_WIDTH, STRIDE_HEIGHT, STRIDE_WIDTH, PAD_TOP, PAD_BOTTOM, PAD_LEFT, PAD_RIGHT>(value);

    let DATA_FORMAT = DataFormat::CHANNELS_FIRST;
    let COUNT_PAD = false;
    test_pooling_const_case<POOLING_OP, DATA_FORMAT, COUNT_PAD, IN_HEIGHT, IN_WIDTH, IN_CHANNELS, POOL_HEIGHT, POOL_WIDTH, STRIDE_HEIGHT, STRIDE_WIDTH, PAD_TOP, PAD_BOTTOM, PAD_LEFT, PAD_RIGHT>(value);
    let COUNT_PAD = true;
    test_pooling_const_case<POOLING_OP, DATA_FORMAT, COUNT_PAD, IN_HEIGHT, IN_WIDTH, IN_CHANNELS, POOL_HEIGHT, POOL_WIDTH, STRIDE_HEIGHT, STRIDE_WIDTH, PAD_TOP, PAD_BOTTOM, PAD_LEFT, PAD_RIGHT>(value);
}

#[test]
fn test_pooling_const() {
    let IN_HEIGHT = u32:5;
    let IN_WIDTH = u32:6;
    let IN_CHANNELS = u32:2;
    let POOL_HEIGHT = u32:3;
    let POOL_WIDTH = u32:2;
    let STRIDE_HEIGHT = u32:2;
    let STRIDE_WIDTH = u32:2;
    let PAD_TOP = u32:1;
    let PAD_BOTTOM = u32:1;
    let PAD_LEFT = u32:1;
    let PAD_RIGHT = u32:1;
    let zero = fixed_point::make_fixed_point<-10>(s16:0);
    let one = fixed_point::make_fixed_point<-10>(s16:1024);
    let min_value = fixed_point_util::min_value<16, -10>();
    let max_value = fixed_point_util::max_value<16, -10>();
    map(
        [zero, one, min_value, max_value],
        test_pooling_const_cases<IN_HEIGHT, IN_WIDTH, IN_CHANNELS, POOL_HEIGHT, POOL_WIDTH, STRIDE_HEIGHT, STRIDE_WIDTH, PAD_TOP, PAD_BOTTOM, PAD_LEFT, PAD_RIGHT>
    );
}

// Test pooling_1d with non-constant input and simple parameters

// TODO inline and remove this function, use pooling_1d with explicit named parameters instead
pub fn pooling_1d_default
    <POOLING_OP: PoolingOperation,
    DATA_FORMAT: DataFormat,
    // Input
    IN_NB: u32, IN_BE: s32,
    IN_DIM_0: u32, IN_DIM_1: u32,
    // Defaults
    OUT_NB: u32 = {IN_NB}, OUT_BE: s32 = {IN_BE},
    ROUNDING: RoundingMode = {RoundingMode::TRN},
    OVERFLOW: OverflowMode = {OverflowMode::WRAP},
    POOL_SIZE: u32 = {u32:3},
    STRIDE: u32 = {u32:1},
    PAD_LEFT: u32 = {u32:0},
    PAD_RIGHT: u32 = {u32:0},
    COUNT_PAD: bool = {false},
    // Natural accumulator: exact for both ops
    ACCUM_NB: u32 = {match POOLING_OP {
        PoolingOperation::MAX => IN_NB,
        PoolingOperation::AVERAGE => IN_NB + std::clog2(POOL_SIZE)
    }},
    ACCUM_BE: s32 = {IN_BE},
    // Derived input dims
    IN_SIZE: u32 = {data_format::to_size_chans(IN_DIM_0, IN_DIM_1, DATA_FORMAT)[0]},
    IN_CHANNELS: u32 = {data_format::to_size_chans(IN_DIM_0, IN_DIM_1, DATA_FORMAT)[1]},
    // Output size
    OUT_SIZE: u32 = {((IN_SIZE + PAD_LEFT + PAD_RIGHT - POOL_SIZE) / STRIDE) + 1},
    // Output dims
    OUT_DIM_0: u32 = {data_format::from_size_chans(OUT_SIZE, IN_CHANNELS, DATA_FORMAT)[0]},
    OUT_DIM_1: u32 = {data_format::from_size_chans(OUT_SIZE, IN_CHANNELS, DATA_FORMAT)[1]},
    >
(
    x: FixedPoint<IN_NB, IN_BE>[IN_DIM_1][IN_DIM_0]
)
-> FixedPoint<OUT_NB, OUT_BE>[OUT_DIM_1][OUT_DIM_0] {
    pooling_1d<
        OUT_NB, OUT_BE,
        ROUNDING, OVERFLOW,
        ACCUM_NB, ACCUM_BE, ROUNDING, OVERFLOW,
        POOLING_OP, POOL_SIZE,
        STRIDE, PAD_LEFT, PAD_RIGHT, COUNT_PAD,
        DATA_FORMAT
    >(x)
}


#[test]
fn test_pooling_1d() {
    let NB = u32:16;
    let BE = s32:0;
    let R = RoundingMode::TRN;
    let O = OverflowMode::WRAP;

    let IN_SIZE = u32:5;
    let CHANNELS = u32:1;
    let OUT_SIZE = u32:3;
    let x_flat = fixed_point_util::make_fixed_points_1d<0>([s16:1,2,3,4,5]);
    let expected_max_flat = fixed_point_util::make_fixed_points_1d<0>([s16:3,4,5]);
    let expected_avg_flat = fixed_point_util::make_fixed_points_1d<0>([s16:2,3,4]);
    let expected_global_max_flat = fixed_point_util::make_fixed_points_1d<0>([s16:5]);
    let expected_global_avg_flat = fixed_point_util::make_fixed_points_1d<0>([s16:3]);

    // CHANNELS_LAST
    let x_last = fixed_point_util::reshape_to_2d<IN_SIZE, CHANNELS>(x_flat);
    let expected_max_last = fixed_point_util::reshape_to_2d<OUT_SIZE, CHANNELS>(expected_max_flat);
    let expected_avg_last = fixed_point_util::reshape_to_2d<OUT_SIZE, CHANNELS>(expected_avg_flat);
    assert_eq(
        expected_max_last,
        pooling_1d_default<PoolingOperation::MAX, DataFormat::CHANNELS_LAST>(x_last)
    );
    assert_eq(
        expected_avg_last,
        pooling_1d_default<PoolingOperation::AVERAGE, DataFormat::CHANNELS_LAST>(x_last)
    );
    assert_eq(
        expected_global_max_flat,
        global_pooling_1d_default<PoolingOperation::MAX, DataFormat::CHANNELS_LAST>(x_last)
    );
    assert_eq(
        expected_global_avg_flat,
        global_pooling_1d_default<PoolingOperation::AVERAGE, DataFormat::CHANNELS_LAST>(x_last)
    );

    // CHANNELS_FIRST
    let x_first = fixed_point_util::reshape_to_2d<CHANNELS, IN_SIZE>(x_flat);
    let expected_max_first = fixed_point_util::reshape_to_2d<CHANNELS, OUT_SIZE>(expected_max_flat);
    let expected_avg_first = fixed_point_util::reshape_to_2d<CHANNELS, OUT_SIZE>(expected_avg_flat);
    assert_eq(
        expected_max_first,
        pooling_1d_default<PoolingOperation::MAX, DataFormat::CHANNELS_FIRST>(x_first)
    );
    assert_eq(
        expected_avg_first,
        pooling_1d_default<PoolingOperation::AVERAGE, DataFormat::CHANNELS_FIRST>(x_first)
    );
    assert_eq(
        expected_global_max_flat,
        global_pooling_1d_default<PoolingOperation::MAX, DataFormat::CHANNELS_FIRST>(x_first)
    );
    assert_eq(
        expected_global_avg_flat,
        global_pooling_1d_default<PoolingOperation::AVERAGE, DataFormat::CHANNELS_FIRST>(x_first)
    );
}

// Regression test: the average is divided at ACCUM_T resolution, so an accumulator with extra
// fractional bits (which is what hls4ml infers) keeps sub-input precision. Dividing at input
// resolution instead would lose it.
#[test]
fn test_pooling_1d_avg_accum_resolution() {
    let R = RoundingMode::TRN;
    let O = OverflowMode::WRAP;

    let OUT_NB = u32:16;
    let OUT_BE = s32:-11;
    let POOL_SIZE = u32:2;
    let STRIDE = u32:2;
    let PAD_LEFT = u32:0;
    let PAD_RIGHT = u32:0;

    // x = [1 LSB, 2 LSB] at 2^-10, pooled by 2; the exact mean is 1.5 LSB
    let x = fixed_point_util::make_fixed_points_2d<-10>(s16[1][2]:[[s16:1], [s16:2]]);

    // accum_t as hls4ml infers it for AveragePooling1D with pool_size 2 over <16, -10>:
    // width 16 + 2*clog2(2) = 18, one extra fractional bit => binary exponent -11.
    // The output keeps that extra bit, so the mean is representable and the difference shows.
    let ACCUM_NB = u32:18;
    let ACCUM_BE = s32:-11;
    let expected = fixed_point_util::make_fixed_points_2d<-11>(s16[1][1]:[[s16:3]]);
    assert_eq(
        expected,
        pooling_1d<OUT_NB, OUT_BE, R, O, ACCUM_NB, ACCUM_BE, R, O,
            PoolingOperation::AVERAGE, POOL_SIZE, STRIDE, PAD_LEFT, PAD_RIGHT, false, DataFormat::CHANNELS_LAST>(x)
    );

    // Dividing at input resolution would give 3 LSB / 2 = 1 LSB at 2^-10, i.e. 2 at 2^-11.
    let ACCUM_NB_NARROW = u32:17;
    let ACCUM_BE_NARROW = s32:-10;
    let wrong = fixed_point_util::make_fixed_points_2d<-11>(s16[1][1]:[[s16:2]]);
    assert_eq(
        wrong,
        pooling_1d<OUT_NB, OUT_BE, R, O, ACCUM_NB_NARROW, ACCUM_BE_NARROW, R, O,
            PoolingOperation::AVERAGE, POOL_SIZE, STRIDE, PAD_LEFT, PAD_RIGHT, false, DataFormat::CHANNELS_LAST>(x)
    );
}

// A max-pooling accumulator wider than the input is legal and changes nothing.
#[test]
fn test_pooling_1d_max_wide_accum() {
    let R = RoundingMode::TRN;
    let O = OverflowMode::WRAP;

    let OUT_NB = u32:16;
    let OUT_BE = s32:-10;
    let POOL_SIZE = u32:2;
    let STRIDE = u32:2;
    let PAD_LEFT = u32:0;
    let PAD_RIGHT = u32:0;
    // ACCUM_NB > IN_NB, and finer than the input as well
    let ACCUM_NB = u32:24;
    let ACCUM_BE = s32:-12;

    let x = fixed_point_util::make_fixed_points_2d<-10>(s16[1][2]:[[s16:1024], [s16:1536]]);
    let expected = fixed_point_util::make_fixed_points_2d<-10>(s16[1][1]:[[s16:1536]]);

    assert_eq(
        expected,
        pooling_1d<OUT_NB, OUT_BE, R, O, ACCUM_NB, ACCUM_BE, R, O,
            PoolingOperation::MAX, POOL_SIZE, STRIDE, PAD_LEFT, PAD_RIGHT, false, DataFormat::CHANNELS_LAST>(x)
    );
}

// The following tests use a narrow ACCUM_T and check the results of the C++ reference

// MAX compares the inputs, then casts the result to ACCUM_T
#[test]
fn test_pooling_1d_max_narrow_accum() {
    let R = RoundingMode::TRN;
    let O = OverflowMode::WRAP;
    // [1.5, 2.5]: the maximum 2.5 wraps to -1.5 in <6, -4>.
    // Casting each input first would wrap 2.5 to -1.5 and give 1.5.
    let x = fixed_point_util::make_fixed_points_2d<-10>(s16[1][2]:[[s16:1536], [s16:2560]]);
    let expected = fixed_point_util::make_fixed_points_2d<-10>(s16[1][1]:[[s16:-1536]]);
    assert_eq(
        expected,
        pooling_1d<u32:16, s32:-10, R, O, u32:6, s32:-4, R, O,
            PoolingOperation::MAX, u32:2, u32:2, u32:0, u32:0, false, DataFormat::CHANNELS_LAST>(x)
    );
}

// AVERAGE adds each exact input to the ACCUM_T sum
#[test]
fn test_pooling_1d_avg_coarse_accum() {
    // [1.1875, 3.28125]: the sum 4.46875 rounds to 4.5 in <10, -4>, so the average is 2.25.
    // Rounding 3.28125 to 3.25 before adding would give 4.4375 and 2.1875.
    let x = fixed_point_util::make_fixed_points_2d<-5>(s8[1][2]:[[s8:38], [s8:105]]);
    let expected = fixed_point_util::make_fixed_points_2d<-10>(s16[1][1]:[[s16:2304]]);
    assert_eq(
        expected,
        pooling_1d<u32:16, s32:-10, RoundingMode::TRN, OverflowMode::WRAP,
            u32:10, s32:-4, RoundingMode::RND_CONV, OverflowMode::WRAP,
            PoolingOperation::AVERAGE, u32:2, u32:2, u32:0, u32:0, false, DataFormat::CHANNELS_LAST>(x)
    );
}

// SAT_SYM changes a sum equal to the minimum of ACCUM_T
#[test]
fn test_pooling_1d_avg_sat_sym() {
    // [-4, -4]: the sum -8 is the minimum of <9, -5>, which SAT_SYM changes to -7.96875.
    // Halved and rounded toward zero: -3.96875.
    let x = fixed_point_util::make_fixed_points_2d<-5>(s8[1][2]:[[s8:-128], [s8:-128]]);
    let expected = fixed_point_util::make_fixed_points_2d<-10>(s16[1][1]:[[s16:-4064]]);
    assert_eq(
        expected,
        pooling_1d<u32:16, s32:-10, RoundingMode::TRN, OverflowMode::WRAP,
            u32:9, s32:-5, RoundingMode::TRN, OverflowMode::SAT_SYM,
            PoolingOperation::AVERAGE, u32:2, u32:2, u32:0, u32:0, false, DataFormat::CHANNELS_LAST>(x)
    );
}

// The element count is not limited to the width of ACCUM_T
#[test]
fn test_pooling_1d_avg_count_wider_than_accum() {
    // [1, 1, 1, 1]: the sum 4 wraps to -4 in <3, 0>, and -4 / 4 = -1.
    let x = fixed_point_util::make_fixed_points_2d<0>(s3[1][4]:[[s3:1], [s3:1], [s3:1], [s3:1]]);
    let expected = fixed_point_util::make_fixed_points_2d<-10>(s16[1][1]:[[s16:-1024]]);
    assert_eq(
        expected,
        pooling_1d<u32:16, s32:-10, RoundingMode::TRN, OverflowMode::WRAP,
            u32:3, s32:0, RoundingMode::TRN, OverflowMode::WRAP,
            PoolingOperation::AVERAGE, u32:4, u32:4, u32:0, u32:0, false, DataFormat::CHANNELS_LAST>(x)
    );
}

// Test pooling_2d with non-constant input and simple parameters

#[test]
fn test_pooling_2d() {
    let NB = u32:16;
    let BE = s32:0;
    let R = RoundingMode::TRN;
    let O = OverflowMode::WRAP;

    let IN_HEIGHT = u32:4;
    let IN_WIDTH = u32:4;
    let CHANNELS = u32:1;
    let OUT_HEIGHT = u32:2;
    let OUT_WIDTH = u32:2;
    let POOL_HEIGHT = u32:2;
    let POOL_WIDTH = u32:2;
    let STRIDE_HEIGHT = u32:2;
    let STRIDE_WIDTH = u32:2;
    let PAD_TOP = u32:0;
    let PAD_BOTTOM = u32:0;
    let PAD_LEFT = u32:0;
    let PAD_RIGHT = u32:0;
    let x_flat = fixed_point_util::make_fixed_points_1d<0>([
        s16:1, 2, 3, 4,
        5, 6, 7, 8,
        9, 10, 11, 12,
        13, 14, 15, 16
    ]);
    let expected_max_flat = fixed_point_util::make_fixed_points_1d<0>([s16:6, 8, 14, 16]);
    let expected_avg_flat = fixed_point_util::make_fixed_points_1d<0>([s16:3, 5, 11, 13]);
    let expected_global_max_flat = fixed_point_util::make_fixed_points_1d<0>([s16:16]);
    let expected_global_avg_flat = fixed_point_util::make_fixed_points_1d<0>([s16:8]);

    // Natural accumulator: max stays in the input type, average needs clog2(2*2) = 2 extra bits
    let ACC_MAX = NB;
    let ACC_AVG = NB + u32:2;

    // CHANNELS_LAST
    let x_last = fixed_point_util::reshape_to_3d<IN_HEIGHT, IN_WIDTH, CHANNELS>(x_flat);
    let expected_max_last = fixed_point_util::reshape_to_3d<OUT_HEIGHT, OUT_WIDTH, CHANNELS>(expected_max_flat);
    let expected_avg_last = fixed_point_util::reshape_to_3d<OUT_HEIGHT, OUT_WIDTH, CHANNELS>(expected_avg_flat);
    assert_eq(
        expected_max_last,
        pooling_2d<NB, BE, R, O, ACC_MAX, BE, R, O, PoolingOperation::MAX, POOL_HEIGHT, POOL_WIDTH, STRIDE_HEIGHT, STRIDE_WIDTH, PAD_TOP, PAD_BOTTOM, PAD_LEFT, PAD_RIGHT, false, DataFormat::CHANNELS_LAST>(x_last)
    );
    assert_eq(
        expected_avg_last,
        pooling_2d<NB, BE, R, O, ACC_AVG, BE, R, O, PoolingOperation::AVERAGE, POOL_HEIGHT, POOL_WIDTH, STRIDE_HEIGHT, STRIDE_WIDTH, PAD_TOP, PAD_BOTTOM, PAD_LEFT, PAD_RIGHT, false, DataFormat::CHANNELS_LAST>(x_last)
    );
    assert_eq(
        expected_global_max_flat,
        global_pooling_2d_default<PoolingOperation::MAX, DataFormat::CHANNELS_LAST>(x_last)
    );
    assert_eq(
        expected_global_avg_flat,
        global_pooling_2d_default<PoolingOperation::AVERAGE, DataFormat::CHANNELS_LAST>(x_last)
    );

    // CHANNELS_FIRST
    let x_first = fixed_point_util::reshape_to_3d<CHANNELS, IN_HEIGHT, IN_WIDTH>(x_flat);
    let expected_max_first = fixed_point_util::reshape_to_3d<CHANNELS, OUT_HEIGHT, OUT_WIDTH>(expected_max_flat);
    let expected_avg_first = fixed_point_util::reshape_to_3d<CHANNELS, OUT_HEIGHT, OUT_WIDTH>(expected_avg_flat);
    assert_eq(
        expected_max_first,
        pooling_2d<NB, BE, R, O, ACC_MAX, BE, R, O, PoolingOperation::MAX, POOL_HEIGHT, POOL_WIDTH, STRIDE_HEIGHT, STRIDE_WIDTH, PAD_TOP, PAD_BOTTOM, PAD_LEFT, PAD_RIGHT, false, DataFormat::CHANNELS_FIRST>(x_first)
    );
    assert_eq(
        expected_avg_first,
        pooling_2d<NB, BE, R, O, ACC_AVG, BE, R, O, PoolingOperation::AVERAGE, POOL_HEIGHT, POOL_WIDTH, STRIDE_HEIGHT, STRIDE_WIDTH, PAD_TOP, PAD_BOTTOM, PAD_LEFT, PAD_RIGHT, false, DataFormat::CHANNELS_FIRST>(x_first)
    );
    assert_eq(
        expected_global_max_flat,
        global_pooling_2d_default<PoolingOperation::MAX, DataFormat::CHANNELS_FIRST>(x_first)
    );
    assert_eq(
        expected_global_avg_flat,
        global_pooling_2d_default<PoolingOperation::AVERAGE, DataFormat::CHANNELS_FIRST>(x_first)
    );
}
