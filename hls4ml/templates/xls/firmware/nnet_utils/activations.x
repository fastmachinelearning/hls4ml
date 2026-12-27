import std;
import fixed_point;

import ap_types.fixed_point_util;
import nnet_utils.lookup_table;

type FixedPoint = fixed_point::FixedPoint;
type RoundingMode = fixed_point_util::RoundingMode;
type OverflowMode = fixed_point_util::OverflowMode;
type LookupTable = lookup_table::LookupTable;

pub fn linear
    <NB_OUT: u32, BE_OUT: s32, ROUNDING: RoundingMode, OVERFLOW: OverflowMode,
    NB_IN: u32, BE_IN: s32, DIM: u32>
(
    x: FixedPoint<NB_IN, BE_IN>[DIM]
) -> FixedPoint<NB_OUT, BE_OUT>[DIM] {

    fixed_point_util::resize_1d<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(x)
}

// =========================================================================
// --------------------------------- ReLU ----------------------------------

pub fn thresholded_relu
    <NB_OUT: u32, BE_OUT: s32, ROUNDING: RoundingMode, OVERFLOW: OverflowMode,
    NB_IN: u32, BE_IN: s32, DIM: u32,
    NB_THRESHOLD: u32, BE_THRESHOLD: s32
    >(
        x: FixedPoint<NB_IN, BE_IN>[DIM],
        threshold: FixedPoint<NB_THRESHOLD, BE_THRESHOLD>)
    -> FixedPoint<NB_OUT, BE_OUT>[DIM] {

    for (i, acc) in 0..DIM {
        let y = if (fixed_point_util::greater(x[i], threshold))
            { fixed_point_util::resize<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(x[i]) }
        else
            { zero!<FixedPoint<NB_OUT, BE_OUT>>() };
        update(acc, i, y)
    }(zero!<FixedPoint<NB_OUT, BE_OUT>[DIM]>())
}

pub fn relu
    <NB_OUT: u32, BE_OUT: s32, ROUNDING: RoundingMode, OVERFLOW: OverflowMode,
    NB_IN: u32, BE_IN: s32, DIM: u32>
    (x: FixedPoint<NB_IN, BE_IN>[DIM]) -> FixedPoint<NB_OUT, BE_OUT>[DIM] {

    thresholded_relu<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(x, zero!<FixedPoint<NB_IN, BE_IN>>())
}

#[test]
fn relu_test() {
    let x = fixed_point_util::make_fixed_points_1d<-10>(sN[16][2]:[
        1536, 1024
    ]);
    let expected = fixed_point_util::make_fixed_points_1d<-10>(sN[16][2]:[
        1536, 1024
    ]);
    assert_eq(expected, relu<16, -10, RoundingMode::TRN, OverflowMode::WRAP>(x));

    let x = fixed_point_util::make_fixed_points_1d<-10>(sN[16][4]:[
        -1536, -1024, 0, -1024
    ]);
    let expected = fixed_point_util::make_fixed_points_1d<-10>(sN[16][4]:[
        0,...
    ]);
    assert_eq(expected, relu<16, -10, RoundingMode::TRN, OverflowMode::WRAP>(x));

    let x = fixed_point_util::make_fixed_points_1d<-10>(sN[16][4]:[
        -1536, -1024, 1024, -1024
    ]);
    let expected = fixed_point_util::make_fixed_points_1d<-10>(sN[16][4]:[
        0, 0, 1024, 0
    ]);
    assert_eq(expected, relu<16, -10, RoundingMode::TRN, OverflowMode::WRAP>(x));

    // Different width and precision
    let x = fixed_point_util::make_fixed_points_1d<-10>(sN[32][4]:[
        -1536, -1024, 1024, -1024
    ]);
    let expected = fixed_point_util::make_fixed_points_1d<-11>(sN[16][4]:[
        0, 0, 2048, 0
    ]);
    assert_eq(expected, relu<16, -11, RoundingMode::TRN, OverflowMode::WRAP>(x));
}

pub fn leaky_relu
    <NB_OUT: u32, BE_OUT: s32, ROUNDING: RoundingMode, OVERFLOW: OverflowMode,
    NB_IN: u32, BE_IN: s32,
    DIM: u32,
    NB_ALPHA: u32, BE_ALPHA: s32>(
        x: FixedPoint<NB_IN, BE_IN>[DIM],
        alpha: FixedPoint<NB_ALPHA, BE_ALPHA>
    ) -> FixedPoint<NB_OUT, BE_OUT>[DIM] {

    for (i, acc) in 0..DIM {
        let y = if (x[i].significand >= 0)
            { fixed_point_util::resize<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(x[i]) }
        else
            { fixed_point_util::resize<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(fixed_point::mul(x[i], alpha)) };
        update(acc, i, y)
    }(zero!<FixedPoint<NB_OUT, BE_OUT>[DIM]>())
}

pub fn elu
    <NB_OUT: u32, BE_OUT: s32, ROUNDING: RoundingMode, OVERFLOW: OverflowMode,
    NB_IN: u32, BE_IN: s32,
    DIM: u32,
    TABLE_SIZE: u32, TABLE_LOG2_STEP: s32>(
        x: FixedPoint<NB_IN, BE_IN>[DIM],
        elu_lut: LookupTable<NB_IN, BE_IN, NB_OUT, BE_OUT, TABLE_SIZE, TABLE_LOG2_STEP>
    ) -> FixedPoint<NB_OUT, BE_OUT>[DIM] {

    for (i, acc) in 0..DIM {
        let y = if (x[i].significand >= 0)
            { fixed_point_util::resize<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(x[i]) }
        else
            { fixed_point_util::resize<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(lookup_table::eval(elu_lut, x[i])) };
        update(acc, i, y)
    }(zero!<FixedPoint<NB_OUT, BE_OUT>[DIM]>())
}

pub fn selu
    <NB_OUT: u32, BE_OUT: s32, ROUNDING: RoundingMode, OVERFLOW: OverflowMode,
    NB_IN: u32, BE_IN: s32,
    DIM: u32,
    TABLE_SIZE: u32, TABLE_LOG2_STEP: s32,
    // Precision required for SELU_SCALE in so that it doesn't introduce rounding errors
    BE_SCALE: s32 = {std::min(s32:-2, BE_OUT - BE_IN - (NB_IN as s32))},
    NB_SCALE: u32 = {(2 - BE_SCALE) as u32}>(
        x: FixedPoint<NB_IN, BE_IN>[DIM],
        selu_lut: LookupTable<NB_IN, BE_IN, NB_OUT, BE_OUT, TABLE_SIZE, TABLE_LOG2_STEP>
    ) -> FixedPoint<NB_OUT, BE_OUT>[DIM] {

    // SELU_SCALE = 1.0507009873554804934193349852946
    // TODO: specify up to 64 bit?
    let SELU_SCALE: FixedPoint<32,-30> = fixed_point::make_fixed_point<-30>(s32: 1128181595);
    const_assert!(NB_SCALE <= 32);

    // Downscale to required precision
    let SELU_SCALE = fixed_point_util::resize<NB_SCALE, BE_SCALE, ROUNDING, OVERFLOW>(SELU_SCALE);


    for (i, acc) in 0..DIM {
        let y = if (x[i].significand >= 0)
            { fixed_point_util::resize<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(fixed_point::mul(SELU_SCALE, x[i])) }
        else
            { fixed_point_util::resize<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(lookup_table::eval(selu_lut, x[i])) };
        update(acc, i, y)
    }(zero!<FixedPoint<NB_OUT, BE_OUT>[DIM]>())
}

pub fn prelu
    <NB_OUT: u32, BE_OUT: s32, ROUNDING: RoundingMode, OVERFLOW: OverflowMode,
    NB_IN: u32, BE_IN: s32,
    DIM: u32,
    NB_ALPHA: u32, BE_ALPHA: s32>(
        x: FixedPoint<NB_IN, BE_IN>[DIM],
        alpha: FixedPoint<NB_ALPHA, BE_ALPHA>[DIM]
    ) -> FixedPoint<NB_OUT, BE_OUT>[DIM] {

    for (i, acc) in 0..DIM {
        let y = if (x[i].significand >= 0)
            { fixed_point_util::resize<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(x[i]) }
        else
            { fixed_point_util::resize<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(fixed_point::mul(alpha[i], x[i])) };
        update(acc, i, y)
    }(zero!<FixedPoint<NB_OUT, BE_OUT>[DIM]>())
}


pub fn softplus
    <NB_OUT: u32, BE_OUT: s32, ROUNDING: RoundingMode, OVERFLOW: OverflowMode,
    NB_IN: u32, BE_IN: s32,
    DIM: u32,
    TABLE_SIZE: u32, TABLE_LOG2_STEP: s32>(
        x: FixedPoint<NB_IN, BE_IN>[DIM],
        lut_non_positive: LookupTable<NB_IN, BE_IN, NB_OUT, BE_OUT, TABLE_SIZE, TABLE_LOG2_STEP>
    ) -> FixedPoint<NB_OUT, BE_OUT>[DIM] {

    // softplus(x) = x + softplus(-x)
    for (i, acc) in 0..DIM {
        let y = if (x[i].significand > 0) {
            let minus_x = fixed_point_util::negate_with_overflow<OverflowMode::SAT>(x[i]);
            fixed_point_util::resize<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(
                fixed_point::add(x[i], lookup_table::eval(lut_non_positive, minus_x))
            )
        } else {
            fixed_point_util::resize<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(lookup_table::eval(lut_non_positive, x[i]))
        };
        update(acc, i, y)
    }(zero!<FixedPoint<NB_OUT, BE_OUT>[DIM]>())
}

pub fn softsign
    <NB_OUT: u32, BE_OUT: s32, ROUNDING: RoundingMode, OVERFLOW: OverflowMode,
    NB_IN: u32, BE_IN: s32,
    DIM: u32,
    TABLE_SIZE: u32, TABLE_LOG2_STEP: s32>(
        x: FixedPoint<NB_IN, BE_IN>[DIM],
        lut_asym: LookupTable<NB_IN, BE_IN, NB_OUT, BE_OUT, TABLE_SIZE, TABLE_LOG2_STEP>
    ) -> FixedPoint<NB_OUT, BE_OUT>[DIM] {

    for (i, acc) in 0..DIM {
        let y = fixed_point_util::resize<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(
            lookup_table::eval_antisymmetric<OVERFLOW>(lut_asym, x[i])
        );
        update(acc, i, y)
    }(zero!<FixedPoint<NB_OUT, BE_OUT>[DIM]>())
}

pub fn sigmoid
    <NB_OUT: u32, BE_OUT: s32, ROUNDING: RoundingMode, OVERFLOW: OverflowMode,
    NB_IN: u32, BE_IN: s32,
    DIM: u32,
    TABLE_SIZE: u32, TABLE_LOG2_STEP: s32>(
        x: FixedPoint<NB_IN, BE_IN>[DIM],
        lut: LookupTable<NB_IN, BE_IN, NB_OUT, BE_OUT, TABLE_SIZE, TABLE_LOG2_STEP>
    ) -> FixedPoint<NB_OUT, BE_OUT>[DIM] {

    for (i, acc) in 0..DIM {
        let y = fixed_point_util::resize<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(lookup_table::eval(lut, x[i]));
        update(acc, i, y)
    }(zero!<FixedPoint<NB_OUT, BE_OUT>[DIM]>())
}

pub fn tanh
    <NB_OUT: u32, BE_OUT: s32, ROUNDING: RoundingMode, OVERFLOW: OverflowMode,
    NB_IN: u32, BE_IN: s32,
    DIM: u32,
    TABLE_SIZE: u32, TABLE_LOG2_STEP: s32>(
        x: FixedPoint<NB_IN, BE_IN>[DIM],
        lut_asym: LookupTable<NB_IN, BE_IN, NB_OUT, BE_OUT, TABLE_SIZE, TABLE_LOG2_STEP>
    ) -> FixedPoint<NB_OUT, BE_OUT>[DIM] {

    for (i, acc) in 0..DIM {
        let y = fixed_point_util::resize<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(
            lookup_table::eval_antisymmetric<OVERFLOW>(lut_asym, x[i])
        );
        update(acc, i, y)
    }(zero!<FixedPoint<NB_OUT, BE_OUT>[DIM]>())
}

// clip(slope * x + shift, 0, 1)
pub fn hard_sigmoid
    <NB_OUT: u32, BE_OUT: s32, ROUNDING: RoundingMode, OVERFLOW: OverflowMode,
    NB_IN: u32, BE_IN: s32, DIM: u32,
    NB_SLOPE: u32, BE_SLOPE: s32,
    NB_SHIFT: u32, BE_SHIFT: s32>(
        x: FixedPoint<NB_IN, BE_IN>[DIM],
        slope: FixedPoint<NB_SLOPE, BE_SLOPE>,
        shift: FixedPoint<NB_SHIFT, BE_SHIFT>
    ) -> FixedPoint<NB_OUT, BE_OUT>[DIM] {

    let ZERO = fixed_point::from_integer(s1:0);
    let ONE = fixed_point::from_integer(s2:1);
    for (i, acc) in 0..DIM {
        let y = fixed_point_util::resize<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(
            fixed_point::add(
                fixed_point::mul(x[i], slope),
                shift)
        );
        let y = fixed_point_util::clip_resize<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(y, ZERO, ONE);
        update(acc, i, y)
    }(zero!<FixedPoint<NB_OUT, BE_OUT>[DIM]>())
}

// 2 * hard_sigmoid(x) - 1
// = clip(2 * slope * x + 2 * shift - 1, -1, 1)
pub fn hard_tanh
    <NB_OUT: u32, BE_OUT: s32, ROUNDING: RoundingMode, OVERFLOW: OverflowMode,
    NB_IN: u32, BE_IN: s32, DIM: u32,
    NB_SLOPE: u32, BE_SLOPE: s32,
    NB_SHIFT: u32, BE_SHIFT: s32>(
        x: FixedPoint<NB_IN, BE_IN>[DIM],
        slope: FixedPoint<NB_SLOPE, BE_SLOPE>,
        shift: FixedPoint<NB_SHIFT, BE_SHIFT>
    ) -> FixedPoint<NB_OUT, BE_OUT>[DIM] {

    let ZERO = fixed_point::from_integer(s1:0);
    let MINUS_ONE = fixed_point::from_integer(s1:-1);
    let ONE = fixed_point::from_integer(s2:1);
    let TWO = fixed_point::from_integer(s3:2);
    // 2 * slope
    let slope_2 = fixed_point::mul(slope, TWO);
    // 2 * shift - 1
    let shift_2 = fixed_point::sub(fixed_point::mul(shift, TWO), ONE);

    for (i, acc) in 0..DIM {
        let y = fixed_point_util::resize<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(
            fixed_point::add(
                fixed_point::mul(x[i], slope_2),
                shift_2)
        );
        let y = fixed_point_util::clip_resize(y, MINUS_ONE, ONE);
        update(acc, i, y)
    }(zero!<FixedPoint<NB_OUT, BE_OUT>[DIM]>())
}

// binary_tanh(x) =
//   -1 | x < 0
//   1  | x >= 0
pub fn binary_tanh<
    NB_OUT: u32, BE_OUT: s32, ROUNDING: RoundingMode, OVERFLOW: OverflowMode,
    NB_IN: u32, BE_IN: s32, DIM: u32>(
        x: FixedPoint<NB_IN, BE_IN>[DIM]
    ) -> FixedPoint<NB_OUT, BE_OUT>[DIM] {

    let ONE = fixed_point::from_integer(s2:1);
    let MINUS_ONE = fixed_point::from_integer(s2:-1);

    for (i, acc) in 0..DIM {
        let y = if (x[i].significand >= 0)
            { ONE }
        else
            { MINUS_ONE };
        let y = fixed_point_util::resize<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(y);
        update(acc, i, y)
    }(zero!<FixedPoint<NB_OUT, BE_OUT>[DIM]>())
}

// ternary_tanh(x) =
//   -1 | x <= -threshold
//   0  | -threshold < x < threshold
//   1  | x >= threshold
pub fn ternary_tanh<
    NB_OUT: u32, BE_OUT: s32, ROUNDING: RoundingMode, OVERFLOW: OverflowMode,
    NB_IN: u32, BE_IN: s32, DIM: u32,
    NB_T: u32, BE_T: s32>(
        x: FixedPoint<NB_IN, BE_IN>[DIM],
        threshold: FixedPoint<NB_T, BE_T>
    ) -> FixedPoint<NB_OUT, BE_OUT>[DIM] {

    let ZERO = fixed_point::from_integer(s2:0);
    let ONE = fixed_point::from_integer(s2:1);
    let MINUS_ONE = fixed_point::from_integer(s2:-1);
    let minus_threshold = fixed_point_util::negate(threshold);

    for (i, acc) in 0..DIM {
        let y = if (fixed_point_util::greater_or_equal(x[i], threshold))
            { ONE }
        else if (fixed_point_util::greater(x[i], minus_threshold))
            { ZERO }
        else
            { MINUS_ONE };
        let y = fixed_point_util::resize<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(y);
        update(acc, i, y)
    }(zero!<FixedPoint<NB_OUT, BE_OUT>[DIM]>())
}

// =========================================================================
// ------------------------------- Argmax ---------------------------------

pub fn argmax
    <NB_OUT: u32, BE_OUT: s32, ROUNDING: RoundingMode, OVERFLOW: OverflowMode,
    NB_IN: u32, BE_IN: s32,
    DIM: u32>
    (y: FixedPoint<NB_IN, BE_IN>[DIM])
    -> FixedPoint<NB_OUT, BE_OUT>[DIM] {
        let y_max = fixed_point_util::max_1d(y);
        let one = fixed_point_util::resize<
            NB_OUT, BE_OUT, ROUNDING, OVERFLOW
        >(fixed_point::from_integer(s2:1));
        for (i, z) in 0..DIM {
            if y[i] == y_max {
                update(z, i, one)
            }
            else {
                z
            }
        }(zero!<FixedPoint<NB_OUT, BE_OUT>[DIM]>())
}

#[test]
fn argmax_test() {
    let x = fixed_point_util::make_fixed_points_1d<-10>(sN[16][2]:[
        1536,
        1024
    ]);
    let expected = fixed_point_util::make_fixed_points_1d<-10>(sN[18][2]:[
        1024,
        0
    ]);
    assert_eq(expected, argmax<18, -10, RoundingMode::TRN, OverflowMode::WRAP>(x));

    let x = fixed_point_util::make_fixed_points_1d<-10>(sN[16][4]:[
        -1536,
        -1024,
        0,
        -1024
    ]);
    let expected = fixed_point_util::make_fixed_points_1d<-10>(sN[18][4]:[
        0,
        0,
        1024,
        0,
    ]);
    assert_eq(expected, argmax<18, -10, RoundingMode::TRN, OverflowMode::WRAP>(x));

    let x = fixed_point_util::make_fixed_points_1d<-10>(sN[16][4]:[
        -1536,
        -1024,
        -512,
        -1024
    ]);
    let expected = fixed_point_util::make_fixed_points_1d<-10>(sN[18][4]:[
        0,
        0,
        1024,
        0,
    ]);
    assert_eq(expected, argmax<18, -10, RoundingMode::TRN, OverflowMode::WRAP>(x));
}

// =========================================================================
// ------------------------------ Softmax ----------------------------------

// Sum with the balanced adder tree of the C++ reference (nnet::reduce with Op_add<accum_t>):
// each level adds pairs of neighbouring partial sums, and an unpaired last one moves up unchanged.
fn reduce_add
    <NB: u32, BE: s32, ROUNDING: RoundingMode, OVERFLOW: OverflowMode, DIM: u32,
    LEVELS: u32 = {std::clog2(DIM)}>
(x: FixedPoint<NB, BE>[DIM]) -> FixedPoint<NB, BE> {
    let sums = for (level, sums) in u32:0..LEVELS {
        let stride = u32:1 << level;
        for (i, sums) in u32:0..DIM {
            if (i & ((stride << 1) - u32:1)) == u32:0 && i + stride < DIM {
                update(sums, i, fixed_point_util::resize<NB, BE, ROUNDING, OVERFLOW>(
                    fixed_point::add(sums[i], sums[i + stride])
                ))
            } else {
                sums
            }
        }(sums)
    }(x);
    sums[0]
}

// The order matters when the sum saturates
#[test]
fn test_reduce_add() {
    let R = RoundingMode::TRN;
    let O = OverflowMode::SAT;
    let x = fixed_point_util::make_fixed_points_1d<0>([s4:7]);
    assert_eq(fixed_point::make_fixed_point<0>(s4:7), reduce_add<4, 0, R, O>(x));
    // (7 + 7) + -8 = 7 + -8 = -1
    let x = fixed_point_util::make_fixed_points_1d<0>([s4:7, 7, -8]);
    assert_eq(fixed_point::make_fixed_point<0>(s4:-1), reduce_add<4, 0, R, O>(x));
    // (7 + 7) + (-8 + -8) = 7 + -8 = -1. Left to right, the sum would be -8.
    let x = fixed_point_util::make_fixed_points_1d<0>([s4:7, 7, -8, -8]);
    assert_eq(fixed_point::make_fixed_point<0>(s4:-1), reduce_add<4, 0, R, O>(x));
    // ((7 + 7) + (-8 + -8)) + 7 = 6. Left to right, the sum would be -1.
    let x = fixed_point_util::make_fixed_points_1d<0>([s4:7, 7, -8, -8, 7]);
    assert_eq(fixed_point::make_fixed_point<0>(s4:6), reduce_add<4, 0, R, O>(x));
}

pub fn softmax_latency
    <NB_OUT: u32, BE_OUT: s32,
    ROUNDING: RoundingMode,
    OVERFLOW: OverflowMode,
    NB_ACCUM: u32, BE_ACCUM: s32, ROUNDING_ACCUM: RoundingMode, OVERFLOW_ACCUM: OverflowMode,
    ROUNDING_INV_IN: RoundingMode, OVERFLOW_INV_IN: OverflowMode,
    NB_IN: u32, BE_IN: s32,
    NB_EXP: u32, BE_EXP: s32, SIZE_EXP: u32, LOG2_STEP_EXP: s32,
    NB_INV_IN: u32, BE_INV_IN: s32, NB_INV: u32, BE_INV: s32, SIZE_INV: u32, LOG2_STEP_INV: s32,
    DIM: u32>(
        y: FixedPoint<NB_IN, BE_IN>[DIM],
        exp_lut: LookupTable<NB_IN, BE_IN, NB_EXP, BE_EXP, SIZE_EXP, LOG2_STEP_EXP>,
        inv_lut: LookupTable<NB_INV_IN, BE_INV_IN, NB_INV, BE_INV, SIZE_INV, LOG2_STEP_INV>,
    ) -> FixedPoint<NB_OUT, BE_OUT>[DIM] {

    // Compute exp() with Lookup Tables, as ACCUM_T
    let exp = lookup_table::eval_1d(exp_lut, y);
    let exp = for (i, acc) in 0..DIM {
        update(acc, i, fixed_point_util::resize<NB_ACCUM, BE_ACCUM, ROUNDING_ACCUM, OVERFLOW_ACCUM>(exp[i]))
    }(zero!<FixedPoint<NB_ACCUM, BE_ACCUM>[DIM]>());

    // Sum all exponents
    let sum_exp = reduce_add<NB_ACCUM, BE_ACCUM, ROUNDING_ACCUM, OVERFLOW_ACCUM>(exp);
    let sum_exp = fixed_point_util::resize<NB_INV_IN, BE_INV_IN, ROUNDING_INV_IN, OVERFLOW_INV_IN>(sum_exp);
    let inv_sum_exp = lookup_table::eval(inv_lut, sum_exp);

    // Compute softmax
    let softmax_result = for (i, inv_vec) in 0..DIM {
        update(inv_vec, i, fixed_point_util::resize<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(
            fixed_point::mul(exp[i], inv_sum_exp)
        ))
    }(zero!<FixedPoint<NB_OUT, BE_OUT>[DIM]>());

    softmax_result
}

// softmax(x) = exp(x[i]) / sum(exp(x[k])
// Stable implementation:
// softmax(x) = exp(-(x_max-x[i])) / sum_k(exp(-(x_max-x[k])))
pub fn softmax_stable
    <NB_OUT: u32, BE_OUT: s32,
    ROUNDING: RoundingMode,
    OVERFLOW: OverflowMode,
    NB_ACCUM: u32, BE_ACCUM: s32, ROUNDING_ACCUM: RoundingMode, OVERFLOW_ACCUM: OverflowMode,
    // x_max - x_i
    NB_INP_NORM: u32, BE_INP_NORM: s32, ROUNDING_INP_NORM: RoundingMode, OVERFLOW_INP_NORM: OverflowMode,
    ROUNDING_INV_IN: RoundingMode, OVERFLOW_INV_IN: OverflowMode,
    NB_IN: u32, BE_IN: s32,
    NB_EXP: u32, BE_EXP: s32, SIZE_EXP: u32, LOG2_STEP_EXP: s32,
    NB_INV_IN: u32, BE_INV_IN: s32, NB_INV: u32, BE_INV: s32, SIZE_INV: u32, LOG2_STEP_INV: s32,
    DIM: u32>(
        x: FixedPoint<NB_IN, BE_IN>[DIM],
        // f(x) = exp(-x)
        exp_neg_lut: LookupTable<NB_INP_NORM, BE_INP_NORM, NB_EXP, BE_EXP, SIZE_EXP, LOG2_STEP_EXP>,
        // f(x) = 1/x
        inv_lut: LookupTable<NB_INV_IN, BE_INV_IN, NB_INV, BE_INV, SIZE_INV, LOG2_STEP_INV>,
    ) -> FixedPoint<NB_OUT, BE_OUT>[DIM] {

    let x_max = fixed_point_util::max_1d(x);
    let one = fixed_point_util::resize<NB_EXP, BE_EXP, RoundingMode::TRN, OverflowMode::SAT>(
        fixed_point::from_integer(s2:1)
    );

    // exp(-(x_max-x_i))
    let exp = for (i, acc) in 0..DIM {
        let d_xmax_xi = fixed_point_util::resize<NB_INP_NORM, BE_INP_NORM, ROUNDING_INP_NORM, OVERFLOW_INP_NORM>(
            fixed_point::sub(x_max, x[i])
        );
        // The maximum is exactly exp(0) = 1, which keeps it strictly above anything else in the first bucket
        let exp_dx = if (d_xmax_xi.significand == 0) { one } else { lookup_table::eval(exp_neg_lut, d_xmax_xi) };
        update(acc, i, fixed_point_util::resize<NB_ACCUM, BE_ACCUM, ROUNDING_ACCUM, OVERFLOW_ACCUM>(exp_dx))
    }(zero!<FixedPoint<NB_ACCUM, BE_ACCUM>[DIM]>());

    // Sum all exponents
    let sum_exp = reduce_add<NB_ACCUM, BE_ACCUM, ROUNDING_ACCUM, OVERFLOW_ACCUM>(exp);
    let sum_exp = fixed_point_util::resize<NB_INV_IN, BE_INV_IN, ROUNDING_INV_IN, OVERFLOW_INV_IN>(sum_exp);
    // 1 / sum(exp)
    let inv_sum_exp = lookup_table::eval(inv_lut, sum_exp);

    // softmax
    let softmax_result = for (i, acc) in 0..DIM {
        update(acc, i, fixed_point_util::resize<NB_OUT, BE_OUT, ROUNDING, OVERFLOW>(
            fixed_point::mul(exp[i], inv_sum_exp)
        ))
    }(zero!<FixedPoint<NB_OUT, BE_OUT>[DIM]>());

    softmax_result
}
