#ifndef LOWER_BOUNDS_INCLUDED
#define LOWER_BOUNDS_INCLUDED

// Whether every element of `v` is at least `lo` (`all_at_least`) or above it (`all_above`), a NaN
// element neither, as the console's ordered compares give. Joined by `&&` or `all()` alone, the compares
// come out of dxc as an AND of ordered compares, and the AMD driver folds an AND of lower bounds into one
// compare of the elements' minimum, which drops a NaN: a NaN element then passes. So each element is
// also tested for a NaN, which neither dxc nor the driver folds away. (The OR of the unordered inverses,
// which the driver also gets right, dxc turns back into the AND where two compares are joined.) Shared
// upper bounds (`a < 1.0f && b < 1.0f`) come out right as an AND. The tests
// compares_with_zero_joined_on_the_gpu and an_and_of_compares_with_zero_is_false_where_one_is_a_nan in
// shaders' emit::buffer_tests.
template <typename T> bool all_at_least(T v, float lo) { return all(v >= lo) && !any(isnan(v)); }
template <typename T> bool all_above(T v, float lo) { return all(v > lo) && !any(isnan(v)); }

#endif
