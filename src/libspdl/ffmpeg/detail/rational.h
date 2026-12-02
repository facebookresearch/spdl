/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <libspdl/core/types.h>

#include <cstddef>
#include <type_traits>

extern "C" {
#include <libavutil/rational.h>
}

namespace spdl::core::detail {

static_assert(sizeof(Rational) == sizeof(AVRational));
static_assert(alignof(Rational) == alignof(AVRational));
static_assert(offsetof(Rational, num) == offsetof(AVRational, num));
static_assert(offsetof(Rational, den) == offsetof(AVRational, den));
static_assert(std::is_trivially_copyable_v<Rational>);

inline AVRational to_av(Rational r) {
  return AVRational{r.num, r.den};
}

inline Rational from_av(AVRational r) {
  return Rational{r.num, r.den};
}

} // namespace spdl::core::detail
