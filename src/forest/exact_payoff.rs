use std::cmp::Ordering;

/// Exact nonnegative floating-point accumulator based on Shewchuk's adaptive
/// nonoverlapping expansion arithmetic (1997).
///
/// Stores payoffs as an exact sum of finite `f64` components without losing
/// small edge costs against arbitrarily large prizes across the full IEEE-754
/// exponent range. Ordinary single-scale sums stay in the zero-allocation
/// `One` or `Two` variants.
#[derive(Clone, Debug)]
pub(crate) enum ExactPayoff {
    /// Single finite `f64` (`+0.0` for zero).
    One(f64),
    /// Two nonoverlapping nonzero finite `f64`s from `two_sum`: `|lo| <= 0.5 * ulp(hi)`.
    Two(f64, f64),
    /// Compressed nonoverlapping expansion in increasing order of magnitude
    /// (all components finite and nonzero, `len >= 3`).
    Many(Vec<f64>),
}

impl ExactPayoff {
    #[inline]
    pub(crate) fn from_nonneg_f64(value: f64) -> Self {
        debug_assert!(value.is_finite() && value >= 0.0);
        Self::One(if value == 0.0 { 0.0 } else { value })
    }

    /// Returns `true` iff the exact value is zero.
    #[inline]
    pub(crate) fn is_zero(&self) -> bool {
        matches!(self, Self::One(x) if *x == 0.0)
    }

    /// Subtracts nonnegative `other` from nonnegative `self` exactly, clamping
    /// to zero whenever `self <= other`.
    #[inline]
    pub(crate) fn sub_assign_saturating(&mut self, other: &Self) {
        if other.is_zero() {
            return;
        }
        if let (Self::One(a), Self::One(b)) = (&*self, other) {
            if *a <= *b {
                *self = Self::One(0.0);
            } else {
                let (hi, lo) = two_sum(*a, -*b);
                debug_assert!(hi.is_finite() && hi > 0.0);
                *self = if lo == 0.0 {
                    Self::One(hi)
                } else {
                    Self::Two(lo, hi)
                };
            }
            return;
        }
        if self.cmp_exact(other) != Ordering::Greater {
            *self = Self::One(0.0);
            return;
        }
        match other {
            Self::One(b) => {
                self.add_f64(-*b)
                    .expect("positive difference of finite nonnegative values cannot overflow");
            }
            Self::Two(b_lo, b_hi) => {
                // Subtract the largest limb first so intermediate sums stay strictly
                // bounded by `f64::MAX` in magnitude even when `b_lo < 0.0`.
                self.add_f64(-*b_hi)
                    .expect("positive difference of finite nonnegative values cannot overflow");
                self.add_f64(-*b_lo)
                    .expect("positive difference of finite nonnegative values cannot overflow");
            }
            Self::Many(b_limbs) => {
                let mut limbs = match std::mem::replace(self, Self::One(0.0)) {
                    Self::One(a) => {
                        let mut v = Vec::with_capacity(b_limbs.len() + 1);
                        if a != 0.0 {
                            v.push(a);
                        }
                        v
                    }
                    Self::Two(lo, hi) => {
                        let mut v = Vec::with_capacity(b_limbs.len() + 2);
                        v.push(lo);
                        v.push(hi);
                        v
                    }
                    Self::Many(v) => v,
                };
                for &b in b_limbs.iter().rev() {
                    grow_expansion(&mut limbs, -b)
                        .expect("positive difference of finite nonnegative values cannot overflow");
                }
                compress_expansion(&mut limbs)
                    .expect("compressed positive difference cannot overflow");
                *self = Self::from_compressed_vec(limbs);
            }
        }
    }

    /// Computes `self - cost` and returns `Some(gain)` iff the exact difference
    /// is strictly positive.
    ///
    /// Both `self` and `cost` must be finite and nonnegative.
    #[inline]
    pub(crate) fn into_positive_gain(self, cost: f64) -> Option<Self> {
        debug_assert!(cost.is_finite() && cost >= 0.0);
        match self {
            Self::One(a) => {
                if a <= cost {
                    return None;
                }
                if cost == 0.0 {
                    return Some(Self::One(a));
                }
                let (hi, lo) = two_sum(a, -cost);
                debug_assert!(hi.is_finite() && hi > 0.0);
                if lo == 0.0 {
                    Some(Self::One(hi))
                } else {
                    Some(Self::Two(lo, hi))
                }
            }
            Self::Two(lo, hi) => {
                if cost == 0.0 {
                    return Some(Self::Two(lo, hi));
                }
                if hi < cost {
                    return None;
                }
                if hi == cost {
                    return (lo > 0.0).then_some(Self::One(lo));
                }
                // `hi > cost >= 0` implies `self > next_down(hi) >= cost`, so
                // the exact difference is strictly positive and bounded by `self`.
                let mut gain = Self::Two(lo, hi);
                gain.add_f64(-cost)
                    .expect("positive difference of finite nonnegative values cannot overflow");
                Some(gain)
            }
            Self::Many(mut limbs) => {
                if cost == 0.0 {
                    return Some(Self::Many(limbs));
                }
                let hi = *limbs.last().expect("Many expansion is non-empty");
                if hi < cost {
                    return None;
                }
                if hi == cost {
                    limbs.pop();
                    let next_hi = *limbs.last().expect("Many has at least 3 limbs");
                    if next_hi <= 0.0 {
                        return None;
                    }
                    compress_expansion(&mut limbs)
                        .expect("compressed positive remainder cannot overflow");
                    return Some(Self::from_compressed_vec(limbs));
                }
                grow_expansion(&mut limbs, -cost)
                    .expect("positive difference of finite nonnegative values cannot overflow");
                compress_expansion(&mut limbs)
                    .expect("compressed positive difference cannot overflow");
                Some(Self::from_compressed_vec(limbs))
            }
        }
    }

    /// Adds a strictly positive `other` payoff into `self`.
    ///
    /// Returns `Err(())` if the accumulated leading limb exceeds the finite `f64` range.
    #[inline]
    pub(crate) fn add_assign(&mut self, other: Self) -> Result<(), ()> {
        if matches!(*self, Self::One(x) if x == 0.0) {
            *self = other;
            return Ok(());
        }
        match other {
            Self::One(b) => self.add_f64(b),
            Self::Two(b_lo, b_hi) => {
                self.add_f64(b_lo)?;
                self.add_f64(b_hi)
            }
            Self::Many(b_limbs) => {
                let mut limbs = match std::mem::replace(self, Self::One(0.0)) {
                    Self::One(a) => {
                        let mut v = Vec::with_capacity(b_limbs.len() + 1);
                        if a != 0.0 {
                            v.push(a);
                        }
                        v
                    }
                    Self::Two(lo, hi) => {
                        let mut v = Vec::with_capacity(b_limbs.len() + 2);
                        v.push(lo);
                        v.push(hi);
                        v
                    }
                    Self::Many(v) => v,
                };
                for &b in b_limbs.iter() {
                    grow_expansion(&mut limbs, b)?;
                }
                compress_expansion(&mut limbs)?;
                *self = Self::from_compressed_vec(limbs);
                Ok(())
            }
        }
    }

    /// Exact comparison between two nonnegative `ExactPayoff` values.
    #[inline]
    pub(crate) fn cmp_exact(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::One(a), Self::One(b)) => a.total_cmp(b),
            (Self::One(a), b) => b.cmp_f64(*a).reverse(),
            (a, Self::One(b)) => a.cmp_f64(*b),
            (Self::Two(a_lo, a_hi), Self::Two(b_lo, b_hi)) => {
                // Both `(a_lo, a_hi)` and `(b_lo, b_hi)` are direct `two_sum` outputs
                // with `a_hi, b_hi > 0`. Adjacent floats have opposite mantissa parity,
                // so they can never both saturate the `0.5 * ulp` midpoint; hence
                // `a_hi != b_hi` strictly determines the exact ordering.
                a_hi.total_cmp(b_hi).then_with(|| a_lo.total_cmp(b_lo))
            }
            (a, b) => cmp_multi_limb(a, b),
        }
    }

    #[inline]
    fn cmp_f64(&self, b: f64) -> Ordering {
        match self {
            Self::One(a) => a.total_cmp(&b),
            Self::Two(lo, hi) => hi.total_cmp(&b).then_with(|| lo.total_cmp(&0.0)),
            Self::Many(limbs) => {
                let hi = *limbs.last().expect("Many expansion is non-empty");
                hi.total_cmp(&b)
                    .then_with(|| limbs[limbs.len() - 2].total_cmp(&0.0))
            }
        }
    }

    #[inline]
    pub(crate) fn add_f64(&mut self, b: f64) -> Result<(), ()> {
        if b == 0.0 {
            return Ok(());
        }
        match self {
            Self::One(a) => {
                if *a == 0.0 {
                    *a = b;
                    return Ok(());
                }
                let (hi, lo) = two_sum(*a, b);
                if !hi.is_finite() {
                    return Err(());
                }
                if lo == 0.0 {
                    *a = if hi == 0.0 { 0.0 } else { hi };
                } else {
                    *self = Self::Two(lo, hi);
                }
                Ok(())
            }
            Self::Two(lo, hi) => {
                let (q1, h0) = two_sum(b, *lo);
                if !q1.is_finite() {
                    return Err(());
                }
                let (q2, h1) = two_sum(q1, *hi);
                if !q2.is_finite() {
                    return Err(());
                }
                let mut buf = [0.0; 3];
                let mut len = 0;
                if h0 != 0.0 {
                    buf[len] = h0;
                    len += 1;
                }
                if h1 != 0.0 {
                    buf[len] = h1;
                    len += 1;
                }
                if q2 != 0.0 {
                    buf[len] = q2;
                    len += 1;
                }
                match len {
                    0 => *self = Self::One(0.0),
                    1 => *self = Self::One(buf[0]),
                    2 => {
                        let (new_hi, new_lo) = two_sum(buf[1], buf[0]);
                        if !new_hi.is_finite() {
                            return Err(());
                        }
                        *self = if new_lo == 0.0 {
                            Self::One(if new_hi == 0.0 { 0.0 } else { new_hi })
                        } else {
                            Self::Two(new_lo, new_hi)
                        };
                    }
                    3 => {
                        *self = compress_3(buf)?;
                    }
                    _ => unreachable!(),
                }
                Ok(())
            }
            Self::Many(limbs) => {
                grow_expansion(limbs, b)?;
                compress_expansion(limbs)?;
                if limbs.len() <= 2 {
                    let owned = std::mem::take(limbs);
                    *self = Self::from_compressed_vec(owned);
                }
                Ok(())
            }
        }
    }

    fn from_compressed_vec(limbs: Vec<f64>) -> Self {
        match limbs.len() {
            0 => Self::One(0.0),
            1 => Self::One(if limbs[0] == 0.0 { 0.0 } else { limbs[0] }),
            2 => {
                let (hi, lo) = two_sum(limbs[1], limbs[0]);
                debug_assert!(hi.is_finite());
                if lo == 0.0 {
                    Self::One(if hi == 0.0 { 0.0 } else { hi })
                } else {
                    Self::Two(lo, hi)
                }
            }
            _ => Self::Many(limbs),
        }
    }

    /// Returns the leading (largest-magnitude) limb of the expansion.
    #[inline]
    pub(crate) fn leading_limb(&self) -> f64 {
        match self {
            Self::One(a) => *a,
            Self::Two(_, hi) => *hi,
            Self::Many(limbs) => *limbs.last().expect("Many expansion is non-empty"),
        }
    }

    /// Returns the exact IEEE-754 round-to-nearest-even `f64` value of a
    /// nonnegative compressed expansion whose sum is finite.
    fn to_rounded_nonneg_f64(&self) -> f64 {
        self.to_rounded_nonneg_f64_with_tiny_sign(0)
    }

    /// Returns `(hi, lo, tail_err)` where `hi` and `lo` are the top two limbs
    /// and `tail_err >= |sum(remaining limbs)|`.
    pub(crate) fn top_two_and_error(&self) -> (f64, f64, f64) {
        match self {
            Self::One(a) => (*a, 0.0, 0.0),
            Self::Two(lo, hi) => (*hi, *lo, 0.0),
            Self::Many(limbs) => {
                let len = limbs.len();
                let hi = limbs[len - 1];
                let lo = limbs[len - 2];
                let mut err = 0.0_f64;
                for &limb in &limbs[..len - 2] {
                    err = next_up_f64(err + limb.abs());
                }
                (hi, lo, err)
            }
        }
    }

    /// Like [`Self::to_rounded_nonneg_f64`], with an optional infinitesimal
    /// tie-breaking perturbation of sign `tiny_sign` (`-1`, `0`, or `+1`)
    /// smaller in magnitude than `f64::from_bits(1)` (`2^-1074`).
    pub(crate) fn to_rounded_nonneg_f64_with_tiny_sign(&self, tiny_sign: i8) -> f64 {
        match self {
            Self::One(a) => *a,
            Self::Two(lo, hi) => {
                if tiny_sign != 0 {
                    if *lo > 0.0 {
                        let half_ulp = (next_up_f64(*hi) - *hi) * 0.5;
                        if *lo == half_ulp {
                            return if tiny_sign > 0 { next_up_f64(*hi) } else { *hi };
                        }
                    } else if *lo < 0.0 {
                        let neg_half_ulp = (next_down_f64(*hi) - *hi) * 0.5;
                        if *lo == neg_half_ulp {
                            return if tiny_sign < 0 {
                                next_down_f64(*hi)
                            } else {
                                *hi
                            };
                        }
                    }
                }
                *hi + *lo
            }
            Self::Many(limbs) => {
                let len = limbs.len();
                let hi = limbs[len - 1];
                let lo = limbs[len - 2];
                let tail = limbs[len - 3];
                debug_assert!(hi > 0.0 && hi.is_finite());
                // `(hi, lo)` is a `two_sum` output, so `hi + lo == hi` unless
                // `lo` sits on an exact half-ULP midpoint and `tail` pushes the
                // remainder strictly past halfway. Because `|tail| >= 2^-1074`,
                // any sub-LSB perturbation (`2^-1075`) cannot alter `tail`'s sign.
                if lo > 0.0 {
                    let half_ulp = (next_up_f64(hi) - hi) * 0.5;
                    if lo == half_ulp && tail > 0.0 {
                        return next_up_f64(hi);
                    }
                } else if lo < 0.0 {
                    let neg_half_ulp = (next_down_f64(hi) - hi) * 0.5;
                    if lo == neg_half_ulp && tail < 0.0 {
                        return next_down_f64(hi);
                    }
                }
                hi
            }
        }
    }
}

/// Rust 1.85-compatible equivalent of `f64::next_up` (stabilized in 1.86).
#[inline]
pub(crate) fn next_up_f64(x: f64) -> f64 {
    const TINY_BITS: u64 = 0x1;
    const CLEAR_SIGN_MASK: u64 = 0x7fff_ffff_ffff_ffff;
    let bits = x.to_bits();
    if x.is_nan() || bits == f64::INFINITY.to_bits() {
        return x;
    }
    let abs = bits & CLEAR_SIGN_MASK;
    let next_bits = if abs == 0 {
        TINY_BITS
    } else if bits == abs {
        bits + 1
    } else {
        bits - 1
    };
    f64::from_bits(next_bits)
}

/// Rust 1.85-compatible equivalent of `f64::next_down` (stabilized in 1.86).
#[inline]
pub(crate) fn next_down_f64(x: f64) -> f64 {
    const NEG_TINY_BITS: u64 = 0x8000_0000_0000_0001;
    const CLEAR_SIGN_MASK: u64 = 0x7fff_ffff_ffff_ffff;
    let bits = x.to_bits();
    if x.is_nan() || bits == f64::NEG_INFINITY.to_bits() {
        return x;
    }
    let abs = bits & CLEAR_SIGN_MASK;
    let next_bits = if abs == 0 {
        NEG_TINY_BITS
    } else if bits == abs {
        bits - 1
    } else {
        bits + 1
    };
    f64::from_bits(next_bits)
}

/// Splits any finite `f64` value `x` exactly as `x = 2.0 * half + bit * 2^-1074`,
/// where `bit` is `-1`, `0`, or `+1`.
#[inline]
pub(crate) fn signed_halve(x: f64) -> (f64, i128) {
    debug_assert!(x.is_finite());
    if x == 0.0 {
        return (0.0, 0);
    }
    let abs_x = x.abs();
    if abs_x >= 2.0 * f64::MIN_POSITIVE {
        (x * 0.5, 0)
    } else {
        // Biased exponent is 0 (subnormal) or 1 (smallest normal binade), so
        // `abs_x.to_bits()` is the exact integer multiple of `2^-1074`.
        let bits = abs_x.to_bits();
        let half = f64::from_bits(bits >> 1).copysign(x);
        let lsb = i128::from(bits & 1);
        let signed_bit = if x < 0.0 { -lsb } else { lsb };
        (half, signed_bit)
    }
}

/// Order-independent exact nonnegative `f64` sum accumulator.
///
/// Accumulates directly in an unscaled Shewchuk expansion so subnormals down
/// to `f64::from_bits(1)` are preserved without loss. If partial sums approach
/// `f64::MAX`, switches lazily to an exact halved representation
/// (`2 * half + odd_lsb_count * 2^-1074`) so finite sums up to the `f64::MAX`
/// rounding threshold never falsely overflow due to summation order.
#[derive(Clone, Debug)]
pub(crate) struct NonnegExactSum {
    state: SumState,
}

#[derive(Clone, Debug)]
enum SumState {
    Unscaled(ExactPayoff),
    Scaled {
        half: ExactPayoff,
        odd_lsb_count: i128,
    },
    Overflowed,
}

impl NonnegExactSum {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            state: SumState::Unscaled(ExactPayoff::One(0.0)),
        }
    }

    #[inline]
    pub(crate) fn from_f64(value: f64) -> Self {
        let mut s = Self::new();
        s.add(value);
        s
    }

    #[inline]
    pub(crate) fn add(&mut self, value: f64) {
        debug_assert!(value.is_finite() && value >= 0.0);
        if value == 0.0 {
            return;
        }
        const SCALE_THRESHOLD: f64 = 0.25 * f64::MAX;

        if let SumState::Unscaled(acc) = &mut self.state {
            if acc.leading_limb() < SCALE_THRESHOLD && value < SCALE_THRESHOLD {
                acc.add_f64(value)
                    .expect("sum below 0.5 * f64::MAX cannot overflow");
                return;
            }
            let old = std::mem::replace(acc, ExactPayoff::One(0.0));
            let mut half = ExactPayoff::One(0.0);
            let mut odd_lsb_count = 0i128;
            let mut push_limb = |limb: f64| {
                let (h, bit) = signed_halve(limb);
                odd_lsb_count += bit;
                half.add_f64(h)
                    .expect("halved finite limbs cannot overflow");
            };
            match old {
                ExactPayoff::One(a) => push_limb(a),
                ExactPayoff::Two(lo, hi) => {
                    push_limb(lo);
                    push_limb(hi);
                }
                ExactPayoff::Many(limbs) => {
                    for limb in limbs {
                        push_limb(limb);
                    }
                }
            }
            self.state = SumState::Scaled {
                half,
                odd_lsb_count,
            };
        }

        if let SumState::Scaled {
            half,
            odd_lsb_count,
        } = &mut self.state
        {
            let (h, bit) = signed_halve(value);
            *odd_lsb_count += bit;
            if half.add_f64(h).is_err() {
                self.state = SumState::Overflowed;
            }
        }
    }

    /// Adds another [`NonnegExactSum`] into `self` exactly.
    pub(crate) fn add_exact(&mut self, other: &Self) {
        if matches!(self.state, SumState::Overflowed) {
            return;
        }
        if matches!(other.state, SumState::Overflowed) {
            self.state = SumState::Overflowed;
            return;
        }
        match (
            self.try_to_normalized_scaled(),
            other.try_to_normalized_scaled(),
        ) {
            (Some((mut ha, ra)), Some((hb, rb))) => {
                let res = match hb {
                    ExactPayoff::One(x) => ha.add_f64(x),
                    ExactPayoff::Two(lo, hi) => ha.add_f64(lo).and_then(|()| ha.add_f64(hi)),
                    ExactPayoff::Many(limbs) => limbs.into_iter().try_for_each(|x| ha.add_f64(x)),
                };
                if res.is_ok() {
                    self.state = SumState::Scaled {
                        half: ha,
                        odd_lsb_count: i128::from(ra) + i128::from(rb),
                    };
                } else {
                    self.state = SumState::Overflowed;
                }
            }
            _ => self.state = SumState::Overflowed,
        }
    }

    /// Exact mathematical comparison between two `NonnegExactSum` accumulators
    /// whose sums have not overflowed scaled accumulation.
    #[cold]
    #[inline(never)]
    pub(crate) fn cmp_exact(&self, other: &Self) -> Ordering {
        match (&self.state, &other.state) {
            (SumState::Unscaled(a), SumState::Unscaled(b)) => a.cmp_exact(b),
            (SumState::Overflowed, SumState::Overflowed) => Ordering::Equal,
            (SumState::Overflowed, _) => Ordering::Greater,
            (_, SumState::Overflowed) => Ordering::Less,
            _ => match (
                self.try_to_normalized_scaled(),
                other.try_to_normalized_scaled(),
            ) {
                (Some((ha, ra)), Some((hb, rb))) => ha.cmp_exact(&hb).then_with(|| ra.cmp(&rb)),
                (None, None) => Ordering::Equal,
                (None, Some(_)) => Ordering::Greater,
                (Some(_), None) => Ordering::Less,
            },
        }
    }

    fn try_to_normalized_scaled(&self) -> Option<(ExactPayoff, i8)> {
        let (mut half, odd_lsb_count) = match &self.state {
            SumState::Unscaled(acc) => {
                let mut half = ExactPayoff::One(0.0);
                let mut odd_lsb_count = 0i128;
                let mut push_limb = |limb: f64| {
                    let (h, bit) = signed_halve(limb);
                    odd_lsb_count += bit;
                    half.add_f64(h)
                        .expect("halved finite limbs cannot overflow");
                };
                match acc {
                    ExactPayoff::One(a) => push_limb(*a),
                    ExactPayoff::Two(lo, hi) => {
                        push_limb(*lo);
                        push_limb(*hi);
                    }
                    ExactPayoff::Many(limbs) => {
                        for &limb in limbs {
                            push_limb(limb);
                        }
                    }
                }
                (half, odd_lsb_count)
            }
            SumState::Scaled {
                half,
                odd_lsb_count,
            } => (half.clone(), *odd_lsb_count),
            SumState::Overflowed => return None,
        };
        let carry_units = odd_lsb_count.div_euclid(2);
        let rem_bit = odd_lsb_count.rem_euclid(2) as i8;
        if carry_units != 0 {
            let mag = carry_units.unsigned_abs();
            let sign = if carry_units < 0 { -1.0 } else { 1.0 };
            let lo_bits = (mag & ((1u128 << 52) - 1)) as u64;
            if lo_bits != 0 {
                let term = f64::from_bits(lo_bits) * sign;
                if half.add_f64(term).is_err() {
                    return None;
                }
            }
            let hi_bits = mag >> 52;
            if hi_bits != 0 {
                let term = (hi_bits as f64) * f64::MIN_POSITIVE * sign;
                if half.add_f64(term).is_err() {
                    return None;
                }
            }
        }
        Some((half, rem_bit))
    }

    /// Returns `(hi, lo, err)` where `hi` is the exact IEEE-754
    /// round-to-nearest-even `f64` sum, `|lo| <= 0.5 * ulp(hi)`, and
    /// `err >= |exact - (hi + lo)|`, or `None` iff the exact sum overflows `f64`.
    #[cold]
    #[inline(never)]
    pub(crate) fn top_two_rounded_and_error(&self) -> Option<(f64, f64, f64)> {
        match &self.state {
            SumState::Unscaled(acc) => {
                let hi = acc.to_rounded_nonneg_f64();
                let (top_hi, top_lo, tail_err) = acc.top_two_and_error();
                let lo = if top_hi != hi {
                    (top_hi - hi) + top_lo
                } else {
                    top_lo
                };
                Some((hi, lo, tail_err))
            }
            SumState::Scaled { .. } => {
                let (half, rem_bit) = self.try_to_normalized_scaled()?;
                let half_rounded = half.to_rounded_nonneg_f64_with_tiny_sign(rem_bit);
                let hi = half_rounded * 2.0;
                if !hi.is_finite() {
                    return None;
                }
                let (half_hi, half_lo, tail_err) = half.top_two_and_error();
                let adj_half_lo = if half_hi != half_rounded {
                    (half_hi - half_rounded) + half_lo
                } else {
                    half_lo
                };
                let lo = adj_half_lo * 2.0;
                let err = if tail_err == 0.0 && rem_bit == 0 {
                    0.0
                } else {
                    let scaled_tail = next_up_f64(tail_err * 2.0);
                    if rem_bit != 0 {
                        next_up_f64(scaled_tail + f64::from_bits(1))
                    } else {
                        scaled_tail
                    }
                };
                Some((hi, lo, err))
            }
            SumState::Overflowed => None,
        }
    }

    /// Finalizes the sum to its exact IEEE-754 round-to-nearest-even `f64`,
    /// returning `None` iff the exact mathematical sum rounds to `+inf`.
    #[inline]
    pub(crate) fn finish(self) -> Option<f64> {
        match &self.state {
            SumState::Unscaled(acc) => Some(acc.to_rounded_nonneg_f64()),
            SumState::Scaled { .. } => {
                let (half, rem_bit) = self.try_to_normalized_scaled()?;
                let half_rounded = half.to_rounded_nonneg_f64_with_tiny_sign(rem_bit);
                let total = half_rounded * 2.0;
                total.is_finite().then_some(total)
            }
            SumState::Overflowed => None,
        }
    }

    /// Finalizes the sum rounded toward $-\infty$, clamped to `f64::MAX` on overflow.
    ///
    /// Guarantees `self.finish_floor() <= exact_sum` strictly in real arithmetic.
    pub(crate) fn finish_floor(&self) -> f64 {
        let Some(rounded) = self.clone().finish() else {
            return f64::MAX;
        };
        let probe = Self::from_f64(rounded);
        if probe.cmp_exact(self) == Ordering::Greater {
            next_down_f64(rounded)
        } else {
            rounded
        }
    }

    /// Computes a directed-rounding-safe lower bound on `(self + b_last) - m_cut`
    /// where `self < m_cut <= f64::MAX`, `0.0 <= b_last <= f64::MAX`, and
    /// `self + b_last >= m_cut`.
    ///
    /// Guarantees `0.0 <= result <= (self + b_last) - m_cut` in exact real
    /// arithmetic without intermediate overflow even when `self + b_last > f64::MAX`.
    pub(crate) fn floor_excess_over_f64(&self, b_last: f64, m_cut: f64) -> f64 {
        debug_assert!(b_last.is_finite() && b_last >= 0.0);
        debug_assert!(m_cut.is_finite() && m_cut >= 0.0);
        if matches!(self.state, SumState::Unscaled(ExactPayoff::One(x)) if x == 0.0) {
            return sub_down_f64(b_last, m_cut);
        }

        let mut total = self.clone();
        total.add(b_last);
        let m_sum = Self::from_f64(m_cut);
        if total.cmp_exact(&m_sum) != Ordering::Greater {
            return 0.0;
        }

        let acc_floor = self.finish_floor();
        let deficit_up = sub_up_f64(m_cut, acc_floor);
        let mut cand = if b_last <= deficit_up {
            0.0
        } else {
            sub_down_f64(b_last, deficit_up)
        };

        // Tighten by up to 2 ULPs when exact comparison confirms `m_cut + next <= total`.
        for _ in 0..2 {
            let next = next_up_f64(cand);
            if !next.is_finite() || next > b_last {
                break;
            }
            let mut probe = Self::from_f64(m_cut);
            probe.add(next);
            if probe.cmp_exact(&total) != Ordering::Greater {
                cand = next;
            } else {
                break;
            }
        }

        debug_assert!({
            let mut lhs = Self::from_f64(m_cut);
            lhs.add(cand);
            lhs.cmp_exact(&total) != Ordering::Greater
        });
        cand
    }
}

/// Exact round-toward-$-\infty$ subtraction for finite nonnegative `x >= d >= 0.0`.
///
/// Returns exact `0.0` when `x <= d`, otherwise guarantees `result <= x - d`
/// strictly in real arithmetic.
#[inline]
pub(crate) fn sub_down_f64(x: f64, d: f64) -> f64 {
    debug_assert!(x.is_finite() && d.is_finite() && x >= 0.0 && d >= 0.0);
    if x <= d {
        return 0.0;
    }
    let (hi, lo) = two_sum(x, -d);
    if lo < 0.0 {
        let down = next_down_f64(hi);
        if down <= 0.0 { 0.0 } else { down }
    } else if hi == 0.0 {
        0.0
    } else {
        hi
    }
}

/// Exact round-toward-$+\infty$ subtraction for nonnegative `x >= 0.0`, `y >= 0.0`.
///
/// Returns `0.0` when `x <= y`, `f64::INFINITY` when `x` is infinite or `NaN`,
/// and otherwise guarantees `result >= x - y` strictly in real arithmetic.
#[inline]
pub(crate) fn sub_up_f64(x: f64, y: f64) -> f64 {
    debug_assert!(y.is_finite() && y >= 0.0);
    if !x.is_finite() {
        return f64::INFINITY;
    }
    if x <= y {
        return 0.0;
    }
    let (hi, lo) = two_sum(x, -y);
    if lo > 0.0 { next_up_f64(hi) } else { hi }
}

/// Computes the order-independent exact rounded `f64` sum of finite nonnegative
/// values, returning `None` iff the exact real sum overflows `f64`.
pub(crate) fn sum_nonneg_f64_exact(values: impl IntoIterator<Item = f64>) -> Option<f64> {
    let mut acc = NonnegExactSum::new();
    for value in values {
        acc.add(value);
    }
    acc.finish()
}

/// Stack-allocated compression for 3 nonoverlapping nonzero limbs, avoiding
/// heap allocation whenever a 3-term sum compresses back to 1 or 2 limbs.
#[inline]
fn compress_3(mut e: [f64; 3]) -> Result<ExactPayoff, ()> {
    let mut q = e[2];
    let mut bottom = 2usize;
    for i in (0..2).rev() {
        let (q_new, h) = two_sum(q, e[i]);
        if !q_new.is_finite() {
            return Err(());
        }
        if h != 0.0 {
            e[bottom] = q_new;
            bottom -= 1;
            q = h;
        } else {
            q = q_new;
        }
    }
    e[bottom] = q;

    let mut out = [0.0; 3];
    let mut top = 0usize;
    for &ei in &e[(bottom + 1)..3] {
        let (q_new, h) = two_sum(ei, q);
        if !q_new.is_finite() {
            return Err(());
        }
        if h != 0.0 {
            out[top] = h;
            top += 1;
        }
        q = q_new;
    }
    if q != 0.0 {
        out[top] = q;
        top += 1;
    }

    match top {
        0 => Ok(ExactPayoff::One(0.0)),
        1 => Ok(ExactPayoff::One(if out[0] == 0.0 { 0.0 } else { out[0] })),
        2 => {
            let (hi, lo) = two_sum(out[1], out[0]);
            if !hi.is_finite() {
                return Err(());
            }
            if lo == 0.0 {
                Ok(ExactPayoff::One(if hi == 0.0 { 0.0 } else { hi }))
            } else {
                Ok(ExactPayoff::Two(lo, hi))
            }
        }
        3 => {
            let mut v = Vec::with_capacity(4);
            v.extend_from_slice(&out);
            Ok(ExactPayoff::Many(v))
        }
        _ => unreachable!(),
    }
}

/// Exact comparison when at least one operand is `Many` and neither is `One`.
fn cmp_multi_limb(a: &ExactPayoff, b: &ExactPayoff) -> Ordering {
    let (a_hi, a_rest): (f64, &[f64]) = match a {
        ExactPayoff::Two(lo, hi) => (*hi, std::slice::from_ref(lo)),
        ExactPayoff::Many(limbs) => {
            let (&hi, rest) = limbs.split_last().expect("Many expansion is non-empty");
            (hi, rest)
        }
        ExactPayoff::One(_) => unreachable!(),
    };
    let (b_hi, b_rest): (f64, &[f64]) = match b {
        ExactPayoff::Two(lo, hi) => (*hi, std::slice::from_ref(lo)),
        ExactPayoff::Many(limbs) => {
            let (&hi, rest) = limbs.split_last().expect("Many expansion is non-empty");
            (hi, rest)
        }
        ExactPayoff::One(_) => unreachable!(),
    };

    // Because both operands are compressed nonoverlapping expansions with positive
    // leading limbs, `next_down(hi) < value < next_up(hi)`. Thus if `a_hi` and
    // `b_hi` are separated by at least two ULPs, their leading limbs decide order.
    if a_hi > next_up_f64(b_hi) {
        return Ordering::Greater;
    }
    if b_hi > next_up_f64(a_hi) {
        return Ordering::Less;
    }

    // `a_hi` and `b_hi` are equal or adjacent floats, so `a_hi - b_hi` is exact
    // (0 or ±ulp <= 2^971) and all remaining limbs are <= ulp, eliminating overflow.
    let mut diff = Vec::with_capacity(a_rest.len() + b_rest.len() + 1);
    diff.extend_from_slice(a_rest);
    let hi_diff = a_hi - b_hi;
    grow_expansion(&mut diff, hi_diff).expect("bounded leading difference cannot overflow");
    for &limb in b_rest.iter().rev() {
        grow_expansion(&mut diff, -limb).expect("bounded lower difference cannot overflow");
    }
    match diff.last().copied() {
        None => Ordering::Equal,
        Some(lead) if lead > 0.0 => Ordering::Greater,
        Some(_) => Ordering::Less,
    }
}

/// Knuth's error-free transformation: for finite `a`, `b` whose sum is finite,
/// returns `(x, y)` such that `x + y == a + b` exactly and `|y| <= 0.5 * ulp(x)`.
#[inline]
pub(crate) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let b_virtual = x - a;
    let a_virtual = x - b_virtual;
    let b_roundoff = b - b_virtual;
    let a_roundoff = a - a_virtual;
    let y = a_roundoff + b_roundoff;
    (x, y)
}

/// Shewchuk's `Grow-Expansion`: adds finite `b` into nonoverlapping expansion `e`
/// (stored in increasing order of magnitude, all nonzero).
fn grow_expansion(e: &mut Vec<f64>, b: f64) -> Result<(), ()> {
    if b == 0.0 {
        return Ok(());
    }
    let mut q = b;
    let mut write = 0;
    for read in 0..e.len() {
        let (q_new, h) = two_sum(q, e[read]);
        if !q_new.is_finite() {
            return Err(());
        }
        q = q_new;
        if h != 0.0 {
            e[write] = h;
            write += 1;
        }
    }
    e.truncate(write);
    if q != 0.0 {
        e.push(q);
    }
    Ok(())
}

/// Shewchuk's `Compress`: reduces a nonoverlapping expansion in place to bounded
/// length while preserving its exact sum and nonoverlapping invariant.
fn compress_expansion(e: &mut Vec<f64>) -> Result<(), ()> {
    let m = e.len();
    if m <= 1 {
        if m == 1 && e[0] == 0.0 {
            e.clear();
        }
        return Ok(());
    }

    let mut q = e[m - 1];
    let mut bottom = m - 1;
    for i in (0..m - 1).rev() {
        let (q_new, h) = two_sum(q, e[i]);
        if !q_new.is_finite() {
            return Err(());
        }
        if h != 0.0 {
            e[bottom] = q_new;
            bottom -= 1;
            q = h;
        } else {
            q = q_new;
        }
    }
    e[bottom] = q;

    let mut top = 0;
    for i in (bottom + 1)..m {
        let (q_new, h) = two_sum(e[i], q);
        if !q_new.is_finite() {
            return Err(());
        }
        if h != 0.0 {
            e[top] = h;
            top += 1;
        }
        q = q_new;
    }
    if q != 0.0 {
        e[top] = q;
        top += 1;
    }
    e.truncate(top);
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Exact dyadic integer oracle representing `value = sign * mag * 2^(-1074)`
    /// using base-2^64 little-endian limbs, covering the entire finite IEEE-754
    /// `f64` range (exponents -1074..=1023, total 2151 bits <= 34 u64 limbs).
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct ExactDyadic {
        neg: bool,
        limbs: Vec<u64>, // canonical: no trailing zeros; empty means 0 (neg = false)
    }

    impl ExactDyadic {
        pub(crate) fn zero() -> Self {
            Self {
                neg: false,
                limbs: Vec::new(),
            }
        }

        pub(crate) fn from_f64(x: f64) -> Self {
            assert!(x.is_finite());
            if x == 0.0 {
                return Self::zero();
            }
            let bits = x.to_bits();
            let neg = (bits >> 63) != 0;
            let exp_bits = ((bits >> 52) & 0x7ff) as i32;
            let frac = bits & ((1u64 << 52) - 1);
            let (mantissa, shift): (u64, usize) = if exp_bits == 0 {
                // Subnormal: value = frac * 2^(-1074)
                (frac, 0)
            } else {
                // Normal: value = (2^52 + frac) * 2^(exp_bits - 1023 - 52)
                // Relative to 2^(-1074), shift = exp_bits - 1.
                ((1u64 << 52) | frac, (exp_bits - 1) as usize)
            };
            let word = shift / 64;
            let bit = shift % 64;
            let mut limbs = vec![0u64; word + 2];
            limbs[word] = mantissa << bit;
            if bit > 0 {
                limbs[word + 1] = mantissa >> (64 - bit);
            }
            let mut out = Self { neg, limbs };
            out.normalize();
            out
        }

        fn from_payoff(p: &ExactPayoff) -> Self {
            match p {
                ExactPayoff::One(x) => Self::from_f64(*x),
                ExactPayoff::Two(lo, hi) => Self::from_f64(*lo).add(&Self::from_f64(*hi)),
                ExactPayoff::Many(limbs) => limbs
                    .iter()
                    .fold(Self::zero(), |acc, &x| acc.add(&Self::from_f64(x))),
            }
        }

        fn normalize(&mut self) {
            while self.limbs.last() == Some(&0) {
                self.limbs.pop();
            }
            if self.limbs.is_empty() {
                self.neg = false;
            }
        }

        fn neg(&self) -> Self {
            if self.limbs.is_empty() {
                Self::zero()
            } else {
                Self {
                    neg: !self.neg,
                    limbs: self.limbs.clone(),
                }
            }
        }

        fn cmp_mag(a: &[u64], b: &[u64]) -> Ordering {
            a.len().cmp(&b.len()).then_with(|| {
                for (&x, &y) in a.iter().rev().zip(b.iter().rev()) {
                    match x.cmp(&y) {
                        Ordering::Equal => continue,
                        ord => return ord,
                    }
                }
                Ordering::Equal
            })
        }

        fn add_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
            let len = a.len().max(b.len());
            let mut out = Vec::with_capacity(len + 1);
            let mut carry = 0u128;
            for i in 0..len {
                let av = u128::from(*a.get(i).unwrap_or(&0));
                let bv = u128::from(*b.get(i).unwrap_or(&0));
                let sum = av + bv + carry;
                out.push(sum as u64);
                carry = sum >> 64;
            }
            if carry != 0 {
                out.push(carry as u64);
            }
            out
        }

        // Requires |a| >= |b|.
        fn sub_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
            let mut out = Vec::with_capacity(a.len());
            let mut borrow = 0i128;
            for (i, &av_word) in a.iter().enumerate() {
                let av = i128::from(av_word);
                let bv = i128::from(*b.get(i).unwrap_or(&0));
                let mut diff = av - bv - borrow;
                if diff < 0 {
                    diff += 1i128 << 64;
                    borrow = 1;
                } else {
                    borrow = 0;
                }
                out.push(diff as u64);
            }
            debug_assert_eq!(borrow, 0);
            out
        }

        pub(crate) fn add(&self, other: &Self) -> Self {
            let mut out = if self.neg == other.neg {
                Self {
                    neg: self.neg,
                    limbs: Self::add_mag(&self.limbs, &other.limbs),
                }
            } else {
                match Self::cmp_mag(&self.limbs, &other.limbs) {
                    Ordering::Greater => Self {
                        neg: self.neg,
                        limbs: Self::sub_mag(&self.limbs, &other.limbs),
                    },
                    Ordering::Less => Self {
                        neg: other.neg,
                        limbs: Self::sub_mag(&other.limbs, &self.limbs),
                    },
                    Ordering::Equal => Self::zero(),
                }
            };
            out.normalize();
            out
        }

        pub(crate) fn sub(&self, other: &Self) -> Self {
            self.add(&other.neg())
        }

        pub(crate) fn cmp_exact(&self, other: &Self) -> Ordering {
            match (self.neg, other.neg) {
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                (false, false) => Self::cmp_mag(&self.limbs, &other.limbs),
                (true, true) => Self::cmp_mag(&other.limbs, &self.limbs),
            }
        }
    }

    #[test]
    fn exact_payoff_matches_dyadic_oracle_across_extreme_scales() {
        let scales = [
            0.0,
            f64::from_bits(1),                     // smallest subnormal (2^-1074)
            f64::from_bits(0x000f_ffff_ffff_ffff), // largest subnormal
            f64::MIN_POSITIVE,                     // 2^-1022
            1e-100,
            1e-40,
            1e-20,
            0.25,
            0.75,
            1.0,
            1.5,
            1e20,
            1e40,
            1e100,
            1e200,
            1e300,
            f64::MAX / 8.0,
            next_down_f64(next_down_f64(f64::MAX)),
            next_down_f64(f64::MAX),
            f64::MAX,
        ];

        // Build multi-scale payoffs spanning 1, 2, 3, and 4+ limbs and compare all pairs.
        let mut payoffs = Vec::new();
        let mut oracles = Vec::new();

        for &a in &scales {
            let p = ExactPayoff::from_nonneg_f64(a);
            payoffs.push(p);
            oracles.push(ExactDyadic::from_f64(a));
        }

        // Accumulate multi-scale combinations, including boundary midpoints and cancellations.
        let half_ulp_max = 2.0_f64.powi(970);
        let max_even = next_down_f64(f64::MAX);
        let combos: &[&[(f64, f64)]] = &[
            &[(1e20, 0.75)],
            &[(1e20, 0.0), (0.75, 0.75)],
            &[(1e40, 0.75), (1e20, 0.25), (1.0, 0.5)],
            &[(1e40, 0.0), (1e20, 1e20), (0.75, 0.5)],
            &[(1e100, 1.0), (1e50, 0.5), (1.0, 0.25), (1e-50, 1e-100)],
            &[(1e300, 1e-300), (1e150, 1e-150), (1.0, f64::from_bits(1))],
            &[(f64::MAX, 0.75)],
            &[(f64::MAX, 1.0)],
            &[(max_even, half_ulp_max)],
            &[(max_even, half_ulp_max / 2.0)],
            &[(2.0_f64.powi(66), 2.0_f64.powi(13))],
            &[
                (2.0_f64.powi(66) - 2.0_f64.powi(14), 0.0),
                (2.0_f64.powi(13), 0.0),
            ],
            &[(2.0_f64.powi(66) + 2.0_f64.powi(15), 2.0_f64.powi(13))],
            &[
                (2.0_f64.powi(66) + 2.0_f64.powi(14), 0.0),
                (2.0_f64.powi(13) - 1.0, 0.0),
            ],
        ];

        for combo in combos {
            let mut acc = ExactPayoff::from_nonneg_f64(0.0);
            let mut oracle = ExactDyadic::zero();
            for &(prize, cost) in *combo {
                let node = ExactPayoff::from_nonneg_f64(prize);
                let oracle_node = ExactDyadic::from_f64(prize);
                let oracle_cost = ExactDyadic::from_f64(cost);
                let oracle_diff = oracle_node.sub(&oracle_cost);
                let gain = node.into_positive_gain(cost);
                assert_eq!(
                    gain.is_some(),
                    oracle_diff.cmp_exact(&ExactDyadic::zero()) == Ordering::Greater
                );
                if let Some(g) = gain {
                    assert_eq!(ExactDyadic::from_payoff(&g), oracle_diff);
                    acc.add_assign(g).unwrap();
                    oracle = oracle.add(&oracle_diff);
                    assert_eq!(ExactDyadic::from_payoff(&acc), oracle);
                }
            }
            payoffs.push(acc);
            oracles.push(oracle);
        }

        // Verify all pairwise comparisons and all gain checks against every scale cost.
        for i in 0..payoffs.len() {
            for j in 0..payoffs.len() {
                assert_eq!(
                    payoffs[i].cmp_exact(&payoffs[j]),
                    oracles[i].cmp_exact(&oracles[j]),
                    "mismatch comparing payoffs[{i}]={:?} and payoffs[{j}]={:?}",
                    payoffs[i],
                    payoffs[j]
                );
            }
            for &cost in &scales {
                let expected = oracles[i].sub(&ExactDyadic::from_f64(cost));
                let expected_pos = expected.cmp_exact(&ExactDyadic::zero()) == Ordering::Greater;
                let actual = payoffs[i].clone().into_positive_gain(cost);
                assert_eq!(
                    actual.is_some(),
                    expected_pos,
                    "gain positivity mismatch for {:?} - {cost}",
                    payoffs[i]
                );
                if let Some(g) = actual {
                    assert_eq!(ExactDyadic::from_payoff(&g), expected);
                }
            }
        }
    }

    #[test]
    fn exact_payoff_reports_overflow_on_f64_max_exceeded() {
        let mut p = ExactPayoff::from_nonneg_f64(f64::MAX);
        assert!(
            p.add_assign(ExactPayoff::from_nonneg_f64(f64::MAX))
                .is_err()
        );

        // `f64::MAX + 2^970` is the exact tie at overflow and rounds to +inf.
        let mut p2 = ExactPayoff::from_nonneg_f64(f64::MAX);
        assert!(
            p2.add_assign(ExactPayoff::from_nonneg_f64(2.0_f64.powi(970)))
                .is_err()
        );

        // `f64::MAX + 2^969` stays representable as a finite leading limb + residual.
        let mut p3 = ExactPayoff::from_nonneg_f64(f64::MAX);
        p3.add_assign(ExactPayoff::from_nonneg_f64(2.0_f64.powi(969)))
            .unwrap();
        assert_eq!(
            ExactDyadic::from_payoff(&p3),
            ExactDyadic::from_f64(f64::MAX).add(&ExactDyadic::from_f64(2.0_f64.powi(969)))
        );
    }

    #[test]
    fn exact_payoff_matches_dyadic_oracle_on_randomized_mixed_scales() {
        let mut rng = 0x5EED_CAFE_1234_5678u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let random_nonneg_f64 = |rng_fn: &mut dyn FnMut() -> u64| -> f64 {
            let bucket = rng_fn() % 10;
            if bucket == 0 {
                return 0.0;
            }
            if bucket == 1 {
                // Positive subnormal (biased exponent 0, nonzero mantissa).
                let frac = (rng_fn() & ((1u64 << 52) - 1)).max(1);
                return f64::from_bits(frac);
            }
            // Normal exponents spanning tiny, medium, and huge scales with headroom below f64::MAX.
            let exp_choices: [i32; 7] = [-1022, -300, -100, -30, 0, 66, 900];
            let exp = exp_choices[(rng_fn() as usize) % exp_choices.len()];
            let frac = rng_fn() & ((1u64 << 52) - 1);
            let biased = ((exp + 1023) as u64) << 52;
            f64::from_bits(biased | frac)
        };

        let mut samples = Vec::new();
        let mut oracles = Vec::new();
        for _ in 0..80 {
            let mut acc = ExactPayoff::from_nonneg_f64(0.0);
            let mut oracle = ExactDyadic::zero();
            let steps = 1 + (next_u64() % 8) as usize;
            for _ in 0..steps {
                let prize = random_nonneg_f64(&mut next_u64);
                let cost = random_nonneg_f64(&mut next_u64);
                let p = ExactPayoff::from_nonneg_f64(prize);
                let op = ExactDyadic::from_f64(prize);
                let oc = ExactDyadic::from_f64(cost);
                let odiff = op.sub(&oc);
                let gain = p.into_positive_gain(cost);
                assert_eq!(
                    gain.is_some(),
                    odiff.cmp_exact(&ExactDyadic::zero()) == Ordering::Greater
                );
                if let Some(g) = gain {
                    assert_eq!(ExactDyadic::from_payoff(&g), odiff);
                    acc.add_assign(g).unwrap();
                    oracle = oracle.add(&odiff);
                    assert_eq!(ExactDyadic::from_payoff(&acc), oracle);
                }
            }
            samples.push(acc);
            oracles.push(oracle);
        }

        for i in 0..samples.len() {
            for j in 0..samples.len() {
                assert_eq!(
                    samples[i].cmp_exact(&samples[j]),
                    oracles[i].cmp_exact(&oracles[j])
                );
            }
        }
    }

    #[test]
    fn sum_nonneg_f64_exact_handles_max_f64_permutations_midpoints_and_overflow() {
        let a = 5.26997861866169e307;
        let b = 5.014558995967927e307;
        let c = 7.69239373399354e307;
        for perm in [
            [a, b, c],
            [a, c, b],
            [b, a, c],
            [b, c, a],
            [c, a, b],
            [c, b, a],
        ] {
            assert_eq!(sum_nonneg_f64_exact(perm), Some(f64::MAX));
        }

        // Exact halfway tie broken upward by tiny third limb (`Many` rounding path).
        let hi = 2.0_f64;
        let half_ulp = (next_up_f64(hi) - hi) * 0.5;
        let tiny = half_ulp * 2.0_f64.powi(-60);
        assert_eq!(
            sum_nonneg_f64_exact([hi, half_ulp, tiny]),
            Some(next_up_f64(hi))
        );
        assert_eq!(sum_nonneg_f64_exact([hi, half_ulp]), Some(hi));

        // True overflow at f64::MAX + 0.5 ULP returns None.
        let half_ulp_max = (f64::MAX - next_down_f64(f64::MAX)) * 0.5;
        assert_eq!(sum_nonneg_f64_exact([f64::MAX, half_ulp_max]), None);
        assert_eq!(sum_nonneg_f64_exact([1.0e308, 1.0e308]), None);

        // Subnormals are preserved without loss (no unconditional halving).
        let tiny_sub = f64::from_bits(1);
        assert_eq!(sum_nonneg_f64_exact([tiny_sub]), Some(tiny_sub));
        assert_eq!(
            sum_nonneg_f64_exact([tiny_sub, tiny_sub, tiny_sub]),
            Some(f64::from_bits(3))
        );

        // Exact half-ULP tie below f64::MAX broken upward by smallest subnormal.
        let max_even = next_down_f64(f64::MAX);
        assert_eq!(
            sum_nonneg_f64_exact([max_even, half_ulp_max]),
            Some(max_even)
        );
        assert_eq!(
            sum_nonneg_f64_exact([max_even, half_ulp_max, tiny_sub]),
            Some(f64::MAX)
        );
        assert_eq!(
            sum_nonneg_f64_exact([tiny_sub, half_ulp_max, max_even]),
            Some(f64::MAX)
        );
    }

    #[test]
    fn nonneg_exact_sum_canonicalizes_negative_subnormal_carry_across_orders() {
        // Adding 2*MIN_POSITIVE + 3*2^-1074 rounds up to even with a negative
        // -2^-1074 roundoff limb; subsequently scaling via 0.3*f64::MAX yields
        // odd_lsb_count == -1, which must canonicalize identically to rem_bit == +1.
        let a = 2.0 * f64::MIN_POSITIVE;
        let b = f64::from_bits(3);
        let c = 0.3 * f64::MAX;

        let perms = [
            [a, b, c],
            [a, c, b],
            [b, a, c],
            [b, c, a],
            [c, a, b],
            [c, b, a],
        ];
        let sums: Vec<NonnegExactSum> = perms
            .iter()
            .map(|p| {
                let mut s = NonnegExactSum::new();
                for &x in p {
                    s.add(x);
                }
                s
            })
            .collect();

        for i in 0..sums.len() {
            for j in 0..sums.len() {
                assert_eq!(
                    sums[i].cmp_exact(&sums[j]),
                    Ordering::Equal,
                    "permutation {i} vs {j} disagreed"
                );
            }
            assert_eq!(sums[i].clone().finish(), sums[0].clone().finish());
            assert_eq!(sums[i].finish_floor(), sums[0].finish_floor());
        }
    }

    #[test]
    fn exact_payoff_sub_assign_saturating_matches_dyadic_oracle() {
        let mut rng = 0x5EED_FACE_CAFE_BEEFu64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let pool = [
            0.0,
            f64::from_bits(1),
            1.0,
            2.0,
            7.0,
            2.0_f64.powi(56),
            2.0_f64.powi(80),
            2.0_f64.powi(150),
            2.0_f64.powi(500),
            f64::MAX / 4.0,
            f64::MAX / 2.0,
        ];

        for _ in 0..100 {
            let mut a = ExactPayoff::from_nonneg_f64(0.0);
            let mut oa = ExactDyadic::zero();
            let mut b = ExactPayoff::from_nonneg_f64(0.0);
            let mut ob = ExactDyadic::zero();

            for _ in 0..4 {
                let va = pool[(next_u64() as usize) % pool.len()];
                if a.add_f64(va).is_ok() {
                    oa = oa.add(&ExactDyadic::from_f64(va));
                }
                let vb = pool[(next_u64() as usize) % pool.len()];
                if b.add_f64(vb).is_ok() {
                    ob = ob.add(&ExactDyadic::from_f64(vb));
                }
            }
            // Introduce negative lower limbs via single-f64 subtractions.
            if let Some(a2) = a.clone().into_positive_gain(1.0) {
                a = a2;
                oa = oa.sub(&ExactDyadic::from_f64(1.0));
            }
            if let Some(b2) = b.clone().into_positive_gain(2.0) {
                b = b2;
                ob = ob.sub(&ExactDyadic::from_f64(2.0));
            }

            let mut diff = a.clone();
            diff.sub_assign_saturating(&b);
            if oa.cmp_exact(&ob) == Ordering::Greater {
                assert_eq!(ExactDyadic::from_payoff(&diff), oa.sub(&ob));
            } else {
                assert!(diff.is_zero());
            }
        }

        // Explicit extreme boundary: f64::MAX minus (f64::MAX - 2.0) == 2.0.
        let mut a = ExactPayoff::from_nonneg_f64(f64::MAX);
        let b = ExactPayoff::from_nonneg_f64(f64::MAX)
            .into_positive_gain(2.0)
            .unwrap();
        a.sub_assign_saturating(&b);
        assert_eq!(
            a.cmp_exact(&ExactPayoff::from_nonneg_f64(2.0)),
            Ordering::Equal
        );
    }
}
