#pragma once

// UTC seconds since 1970 of a broken-down UTC time, for C libraries without timegm (vitasdk's newlib). Fields are taken as
// they are (no normalisation): tm_year from 1900, tm_mon 0..11, tm_mday 1..31, and the time of day.

#include "base/bytes.h"

#include <ctime>

namespace gt3r {

inline s64 utc_seconds(const std::tm& t) {
    // Days from 1970-01-01 to the date (Howard Hinnant's days_from_civil).
    s64 y = s64(t.tm_year) + 1900;
    const s64 m = s64(t.tm_mon) + 1;
    y -= m <= 2;
    const s64 era = (y >= 0 ? y : y - 399) / 400;
    const s64 yoe = y - era * 400;
    const s64 doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + s64(t.tm_mday) - 1;
    const s64 doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    const s64 days = era * 146097 + doe - 719468;
    return days * 86400 + s64(t.tm_hour) * 3600 + s64(t.tm_min) * 60 + s64(t.tm_sec);
}

} // namespace gt3r
