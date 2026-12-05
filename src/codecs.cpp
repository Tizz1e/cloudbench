#include "cloudbench/cloudbench.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <zstd.h>

namespace cloudbench {
namespace {
constexpr unsigned header_size = 24;
constexpr unsigned limit = 64 * 1024 * 1024;
enum Method : std::uint8_t {
    raw, zstd, delta, dedup, millimeter, morton_map, rounded_map,
    compact_rounded_map
};
void check(bool valid, const char *message) {
    if (!valid)
        throw std::invalid_argument(message);
}
void append32(Bytes &dst, std::uint32_t value) {
    for (unsigned shift = 0; shift < 32; shift += 8)
        dst.push_back(value >> shift);
}
unsigned read32(View src, size_t off) {
    unsigned v = 0;
    for (unsigned i = 0; i < 4; ++i)
        v |= unsigned(src[off + i]) << (8 * i);
    return v;
}
size_t zcheck(size_t value) {
    if (ZSTD_isError(value))
        throw std::runtime_error(ZSTD_getErrorName(value));
    return value;
}
Bytes compress(View data, int level) {
    Bytes out(ZSTD_compressBound(data.size()));
    out.resize(zcheck(ZSTD_compress(out.data(), out.size(), data.data(),
                                   data.size(), level)));
    return out;
}
Bytes make_frame(View payload, Method method, bool grid, unsigned stride,
                 unsigned input, unsigned kept) {
    Bytes frame = {'C', 'L', 'D', 1, method, static_cast<uint8_t>(grid), 0, 0};
    frame.reserve(header_size + payload.size());
    append32(frame, stride);
    append32(frame, input);
    append32(frame, kept);
    append32(frame, payload.size());
    frame.insert(frame.end(), payload.begin(), payload.end());
    return frame;
}
// A byte lane holds the same byte of the same field across records. Modular
// differencing preserves every bit, including float NaNs and signed zeros.
Bytes transform(View records, unsigned stride, bool inverse) {
    Bytes out(records.size());
    size_t count = records.size() / stride;
    for (unsigned col = 0; col < stride; ++col) {
        std::uint8_t prev = 0;
        for (size_t r = 0; r < count; ++r) {
            size_t lane = col * count + r, row = r * stride + col;
            if (inverse) {
                prev += records[lane];
                out[row] = prev;
            } else {
                out[lane] = records[row] - prev;
                prev = records[row];
            }
        }
    }
    return out;
}
void put32(std::span<uint8_t> dst, size_t off, uint32_t value) {
    for (unsigned j = 0; j < 4; ++j)
        dst[off + j] = value >> (8 * j);
}
constexpr int32_t grid_limit = 1 << 28;
constexpr uint32_t zero_return = 0x80000000u;
float from_mm(int32_t v) { return static_cast<float>(v / 1000.0); }
bool exact_mm(uint32_t bits, int32_t &coordinate) {
    double mm = double(std::bit_cast<float>(bits)) * 1000.;
    if (!(std::abs(mm) <= grid_limit))
        return false;
    coordinate = static_cast<int32_t>(std::round(mm));
    return std::bit_cast<uint32_t>(from_mm(coordinate)) == bits;
}

// Return false on the first coordinate that cannot be represented bit-exactly.
bool millimeters(View records, unsigned stride, Bytes &out, bool inverse) {
    out.assign(records.begin(), records.end());
    std::array<int32_t, 3> previous{};
    uint32_t prev_word = 0, prev_diff = 0;
    for (size_t pos = 0; pos < records.size(); pos += stride) {
        std::array<int32_t, 3> xyz{};
        bool empty = true;
        for (size_t axis = 0; axis < 3; ++axis) {
            uint32_t bits = read32(records, pos + axis * 4);
            if (inverse) {
                if (axis == 0 && bits == zero_return)
                    break;
                auto v =
                    std::bit_cast<int32_t>(uint32_t(previous[axis]) + bits);
                check(v >= -grid_limit && v <= grid_limit,
                      "invalid grid coordinate");
                xyz[axis] = v;
                empty = false;
            } else {
                if (!exact_mm(bits, xyz[axis]))
                    return false;
                if (xyz[axis] != 0)
                    empty = false;
            }
        }
        for (size_t axis = 0; axis < 3; ++axis) {
            uint32_t word;
            if (inverse)
                word = std::bit_cast<uint32_t>(from_mm(xyz[axis]));
            else if (empty)
                word = axis == 0 ? zero_return : 0;
            else
                word = uint32_t(xyz[axis]) - uint32_t(previous[axis]);
            put32(out, pos + axis * 4, word);
        }
        if (!empty)
            previous = xyz;
        // Livox offset_time grows almost linearly; transformation remains
        // invertible for any other 32-bit field in the same position.
        if (stride >= 16) {
            uint32_t word = read32(records, pos + 12);
            if (inverse) {
                prev_diff += word;
                prev_word += prev_diff;
                put32(out, pos + 12, prev_word);
            } else {
                auto diff = word - prev_word;
                put32(out, pos + 12, diff - prev_diff);
                prev_diff = diff;
                prev_word = word;
            }
        }
    }
    return true;
}
// Keep the return bitmap separate so missing returns do not interrupt the
// spatial residual streams. Empty lane tails are zero and compress cheaply.
Bytes grid_lanes(View input, unsigned stride, size_t count, bool inverse) {
    size_t mask_bytes = (count + 7) / 8;
    size_t size = count * stride;
    Bytes out(inverse ? size : size + mask_bytes);
    size_t valid = 0;
    for (size_t r = 0; r < count; ++r) {
        size_t pos = r * stride;
        bool empty = inverse ? bool(input[size + r / 8] & (1u << (r % 8)))
                             : read32(input, pos) == zero_return;
        if (empty) {
            if (inverse)
                put32(out, pos, zero_return);
            else
                out[size + r / 8] |= 1u << (r % 8);
        } else {
            for (size_t axis = 0; axis < 3; ++axis) {
                size_t base = axis * 4 * count + valid;
                uint32_t value = 0;
                if (!inverse) {
                    auto word = read32(input, pos + 4 * axis);
                    value = (word << 1) ^ (0u - (word >> 31));
                }
                for (unsigned j = 0; j < 4; ++j) {
                    if (inverse)
                        value |= uint32_t(input[base + j * count]) << (8 * j);
                    else
                        out[base + j * count] = value >> (8 * j);
                }
                if (inverse)
                    put32(out, pos + 4 * axis,
                          (value >> 1) ^ (0u - (value & 1)));
            }
            ++valid;
        }
        for (size_t col = 12; col < stride; ++col) {
            if (inverse)
                out[pos + col] = input[col * count + r];
            else
                out[col * count + r] = input[pos + col];
        }
    }
    return out;
}
Bytes compact(Block b) {
    size_t count = b.records.size() / b.stride, budget = count / 5;
    std::unordered_set<std::string_view> seen;
    seen.reserve(count);
    Bytes out;
    out.reserve(b.records.size());
    for (size_t pos = 0; pos < b.records.size(); pos += b.stride) {
        auto row = b.records.subspan(pos, b.stride);
        std::string_view xyz(reinterpret_cast<const char *>(row.data()), 12);
        if (budget && !seen.insert(xyz).second) {
            --budget;
            continue;
        }
        out.insert(out.end(), row.begin(), row.end());
    }
    return out;
}
Bytes pack(Block b, Method method) {
    check(b.stride >= 12 && b.stride <= 4096 && b.records.size() <= limit &&
              b.records.size() % b.stride == 0,
          "invalid packed block");
    View data = b.records;
    Bytes kept, lanes, compressed, grid;
    bool on_grid =
        method == millimeter && millimeters(data, b.stride, grid, false);
    if (on_grid) {
        grid = grid_lanes(grid, b.stride, b.records.size() / b.stride, false);
        data = grid;
    }
    if (method == dedup) {
        kept = compact(b);
        data = kept;
    }
    unsigned count =
        (method == dedup ? kept.size() : b.records.size()) / b.stride;
    if (!on_grid &&
        (method == delta || method == dedup || method == millimeter)) {
        lanes = transform(data, b.stride, false);
        data = lanes;
    }
    if (method != raw) {
        compressed = compress(data, method == millimeter ? 9 : 1);
        data = compressed;
    }
    return make_frame(data, method, on_grid, b.stride,
                      b.records.size() / b.stride, count);
}

constexpr auto map_stride = MapUpdateEncoder::record_size;
constexpr uint32_t morton_axis_limit = 1u << 21;
constexpr uint64_t morton_key_limit = uint64_t{1} << 63;
constexpr size_t morton_origin_bytes = 12;
constexpr size_t morton_max_point_bytes = 10; // Up to 9 for the key delta, one tag.
constexpr size_t rounded_prefix_size = 8;
constexpr size_t compact_rounded_prefix_size = 12;
constexpr size_t compact_rounded_point_limit = 2048;

uint64_t spread_bits(uint64_t bits) {
    bits = (bits | bits << 32) & 0x001f00000000ffffULL;
    bits = (bits | bits << 16) & 0x001f0000ff0000ffULL;
    bits = (bits | bits << 8) & 0x100f00f00f00f00fULL;
    bits = (bits | bits << 4) & 0x10c30c30c30c30c3ULL;
    return (bits | bits << 2) & 0x1249249249249249ULL;
}
uint32_t compact_bits(uint64_t bits) {
    bits &= 0x1249249249249249ULL;
    bits = (bits ^ bits >> 2) & 0x10c30c30c30c30c3ULL;
    bits = (bits ^ bits >> 4) & 0x100f00f00f00f00fULL;
    bits = (bits ^ bits >> 8) & 0x001f0000ff0000ffULL;
    bits = (bits ^ bits >> 16) & 0x001f00000000ffffULL;
    return (bits ^ bits >> 32) & (morton_axis_limit - 1);
}

void append_key_delta(Bytes &out, uint64_t value) {
    while (value >= 128) {
        out.push_back(128 | (value & 127));
        value >>= 7;
    }
    out.push_back(value);
}
uint64_t read_key_delta(View data, size_t &position) {
    uint64_t value = 0;
    for (unsigned shift = 0; shift < 63; shift += 7) {
        check(position < data.size(), "truncated Morton delta");
        auto byte = data[position++];
        value |= uint64_t(byte & 127) << shift;
        if (byte < 128) {
            check(shift == 0 || byte != 0, "noncanonical Morton delta");
            return value;
        }
    }
    throw std::invalid_argument("invalid Morton delta");
}

// Store a shared integer origin, increasing Morton keys as deltas, and a
// separate tag lane. Out-of-grid coordinates use the existing exact codec.
Bytes morton_data(View records, int32_t step) {
    if (records.empty())
        return {};
    struct Point {
        std::array<int32_t, 3> xyz;
        uint8_t tag;
    };
    const auto count = records.size() / map_stride;
    std::vector<Point> points;
    points.reserve(count);
    std::array<int32_t, 3> origin;
    origin.fill(grid_limit);
    for (size_t pos = 0; pos < records.size(); pos += map_stride) {
        Point point;
        for (size_t axis = 0; axis < 3; ++axis) {
            if (!exact_mm(read32(records, pos + 4 * axis), point.xyz[axis]))
                return {};
            if (step != 1) {
                if (point.xyz[axis] % step)
                    return {};
                point.xyz[axis] /= step;
            }
            origin[axis] = std::min(origin[axis], point.xyz[axis]);
        }
        point.tag = records[pos + 12];
        points.push_back(point);
    }
    std::vector<std::pair<uint64_t, uint8_t>> entries;
    entries.reserve(count);
    for (const auto &point : points) {
        uint64_t key = 0;
        for (size_t axis = 0; axis < 3; ++axis) {
            const auto coordinate = uint32_t(point.xyz[axis] - origin[axis]);
            if (coordinate >= morton_axis_limit)
                return {};
            key |= spread_bits(coordinate) << axis;
        }
        entries.emplace_back(key, point.tag);
    }
    std::sort(entries.begin(), entries.end());
    Bytes data;
    data.reserve(morton_origin_bytes + 4 * count);
    for (auto coordinate : origin)
        append32(data, uint32_t(coordinate));
    uint64_t last = 0;
    for (const auto &entry : entries) {
        const auto key = entry.first;
        append_key_delta(data, key - last);
        last = key;
    }
    for (const auto &entry : entries)
        data.push_back(entry.second);
    return data;
}

Bytes pack_morton_map(View records, int32_t step = 1) {
    auto data = morton_data(records, step);
    if (data.empty())
        return {};
    const auto count = records.size() / map_stride;
    return make_frame(compress(data, 1), morton_map, false, map_stride, count, count);
}

Bytes expand(View payload, size_t minimum, size_t maximum) {
    check(zcheck(ZSTD_findFrameCompressedSize(payload.data(), payload.size())) ==
              payload.size(), "extra compressed map payload");
    const auto size = ZSTD_getFrameContentSize(payload.data(), payload.size());
    check(size >= minimum && size <= maximum, "invalid map payload size");
    Bytes data(size);
    check(zcheck(ZSTD_decompress(data.data(), data.size(), payload.data(),
                                 payload.size())) == size,
          "decoded map length mismatch");
    return data;
}

Decoded unpack_morton_data(View data, uint32_t count, int32_t step) {
    check(data.size() >= morton_origin_bytes + 2 * size_t(count) &&
              data.size() <= morton_origin_bytes + morton_max_point_bytes * count,
          "invalid Morton data size");

    std::array<int32_t, 3> origin;
    for (size_t axis = 0; axis < 3; ++axis) {
        origin[axis] = std::bit_cast<int32_t>(read32(data, axis * 4));
        check(origin[axis] >= -grid_limit && origin[axis] <= grid_limit,
              "invalid Morton origin");
    }
    View keys = data.subspan(morton_origin_bytes,
                             data.size() - morton_origin_bytes - count);
    View tags = data.last(count);
    Bytes records;
    records.reserve(size_t(count) * map_stride);
    uint64_t key = 0;
    size_t position = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto difference = read_key_delta(keys, position);
        check(difference < morton_key_limit - key, "Morton key overflow");
        check(!i || difference != 0 || tags[i - 1] < tags[i],
              "invalid tag order for repeated Morton key");
        key += difference;
        for (size_t axis = 0; axis < 3; ++axis) {
            const auto cell = origin[axis] + int32_t(compact_bits(key >> axis));
            const auto coordinate = int64_t(cell) * step;
            check(coordinate >= -grid_limit && coordinate <= grid_limit,
                  "invalid Morton coordinate");
            append32(records, std::bit_cast<uint32_t>(from_mm(int32_t(coordinate))));
        }
        records.push_back(tags[i]);
    }
    check(position == keys.size(), "extra Morton deltas");
    return {std::move(records), map_stride, count};
}

Decoded unpack_morton_map(View frame, int32_t step = 1) {
    const auto count = read32(frame, 12);
    auto data = expand(frame.subspan(header_size),
                       morton_origin_bytes + 2 * size_t(count),
                       morton_origin_bytes + morton_max_point_bytes * count);
    return unpack_morton_data(data, count, step);
}

Decoded unpack(View frame, Method method) {
    check(frame_size(frame) == frame.size() && frame[4] == method,
          "unexpected frame");
    unsigned stride = read32(frame, 8), count = read32(frame, 12),
             kept = read32(frame, 16);
    size_t size = size_t(kept) * stride;
    View payload = frame.subspan(header_size);
    if (frame[5])
        size += (kept + 7) / 8;
    Bytes data(size);
    if (method == raw) {
        check(size == payload.size(), "raw length mismatch");
        std::copy(payload.begin(), payload.end(), data.begin());
    } else {
        check(zcheck(ZSTD_findFrameCompressedSize(
                  payload.data(), payload.size())) == payload.size(),
              "extra payload");
        check(zcheck(ZSTD_decompress(data.data(), size, payload.data(),
                                     payload.size())) == size,
              "decoded length mismatch");
        if (!frame[5] &&
            (method == delta || method == dedup || method == millimeter))
            data = transform(data, stride, true);
        if (frame[5]) {
            data = grid_lanes(data, stride, kept, true);
            Bytes restored;
            millimeters(data, stride, restored, true);
            data = std::move(restored);
        }
    }
    return {std::move(data), stride, count};
}

bool grid_center(View point, int32_t step, std::span<uint8_t> center) {
    center[12] = point[12];
    for (size_t axis = 0; axis < 12; axis += 4) {
        const double value = std::bit_cast<float>(read32(point, axis));
        const auto cell = std::round(value * 1000 / step);
        const auto millimeters = cell * step;
        if (std::abs(millimeters) > grid_limit)
            return false;
        const auto coordinate = from_mm(int32_t(millimeters));
        const auto bits = std::bit_cast<uint32_t>(coordinate);
        int32_t restored;
        if (!exact_mm(bits, restored) || restored != millimeters ||
            std::abs(coordinate - value) > step / 2000.0)
            return false;
        put32(center, axis, bits);
    }
    return true;
}

size_t compact_rounded_maximum(size_t count) {
    return compact_rounded_prefix_size + morton_origin_bytes + count * map_stride;
}

Bytes pack_rounded_subframes(View centers, View exceptions, uint32_t step,
                            size_t count) {
    auto grid = pack_morton_map(centers, int32_t(step));
    if (grid.empty() && !centers.empty())
        grid = pack({centers, map_stride}, millimeter);
    auto exact = exceptions.empty() ? Bytes{} : pack({exceptions, map_stride}, delta);
    Bytes payload;
    payload.reserve(rounded_prefix_size + grid.size() + exact.size());
    append32(payload, step);
    append32(payload, grid.size());
    payload.insert(payload.end(), grid.begin(), grid.end());
    payload.insert(payload.end(), exact.begin(), exact.end());
    return make_frame(payload, rounded_map, false, map_stride, count, count);
}

Bytes pack_rounded_map(View centers, View exceptions, uint32_t step) {
    const auto count = (centers.size() + exceptions.size()) / map_stride;
    if (count > compact_rounded_point_limit)
        return pack_rounded_subframes(centers, exceptions, step, count);

    auto grid = centers.empty() ? Bytes{} : morton_data(centers, int32_t(step));
    View remainder = exceptions;
    Bytes combined;
    if (grid.empty() && !centers.empty()) {
        if (exceptions.empty()) {
            remainder = centers;
        } else {
            combined.reserve(centers.size() + exceptions.size());
            combined.insert(combined.end(), centers.begin(), centers.end());
            combined.insert(combined.end(), exceptions.begin(), exceptions.end());
            remainder = combined;
        }
    }
    const auto exact = transform(remainder, map_stride, false);
    Bytes data;
    data.reserve(compact_rounded_prefix_size + grid.size() + exact.size());
    append32(data, step);
    append32(data, grid.empty() ? 0 : centers.size() / map_stride);
    append32(data, grid.size());
    data.insert(data.end(), grid.begin(), grid.end());
    data.insert(data.end(), exact.begin(), exact.end());
    return make_frame(compress(data, 1), compact_rounded_map, false, map_stride,
                      count, count);
}

Decoded unpack_rounded_map(View frame) {
    const auto payload = frame.subspan(header_size);
    const auto step = read32(payload, 0), grid_size = read32(payload, 4);
    check(step && step <= grid_limit &&
              grid_size <= payload.size() - rounded_prefix_size,
          "invalid rounded map layout");
    const auto grid = payload.subspan(rounded_prefix_size, grid_size);
    const auto exact = payload.subspan(rounded_prefix_size + grid_size);
    const auto expected = read32(frame, 12);
    auto verify_part = [](View part, Method method, bool centers) {
        if (part.empty())
            return 0u;
        check(frame_size(part) == part.size() && read32(part, 8) == map_stride &&
                  (part[4] == method || (centers && part[4] == morton_map)),
              "invalid rounded map subframe");
        return read32(part, 12);
    };
    check(verify_part(grid, millimeter, true) + verify_part(exact, delta, false) ==
              expected,
          "rounded map point count mismatch");
    if (grid.empty())
        return unpack(exact, delta);
    auto decoded = grid[4] == morton_map ? unpack_morton_map(grid, step)
                                         : unpack(grid, millimeter);
    if (!exact.empty()) {
        auto tail = unpack(exact, delta);
        decoded.records.insert(decoded.records.end(), tail.records.begin(), tail.records.end());
    }
    decoded.input_count = expected;
    return decoded;
}

Decoded unpack_compact_rounded_map(View frame) {
    const auto count = read32(frame, 12);
    const auto data = expand(frame.subspan(header_size), compact_rounded_prefix_size,
                             compact_rounded_maximum(count));
    const auto step = read32(data, 0), grid_count = read32(data, 4), grid_size = read32(data, 8);
    const auto body_size = data.size() - compact_rounded_prefix_size;
    check(step && step <= grid_limit && grid_count <= count && grid_size <= body_size &&
              bool(grid_count) == bool(grid_size) &&
              body_size - grid_size == size_t(count - grid_count) * map_stride,
          "invalid compact rounded map layout");
    const auto remainder = View(data).subspan(compact_rounded_prefix_size + grid_size);
    Bytes records;
    if (grid_count) {
        records = unpack_morton_data(View(data).subspan(compact_rounded_prefix_size, grid_size),
                                     grid_count, int32_t(step)).records;
    }
    if (!remainder.empty()) {
        auto exact = transform(remainder, map_stride, true);
        if (records.empty())
            return {std::move(exact), map_stride, count};
        records.insert(records.end(), exact.begin(), exact.end());
    }
    return {std::move(records), map_stride, count};
}

size_t table_capacity(size_t current, size_t maximum, size_t count) {
    if (count <= current - current / 4)
        return current;
    size_t capacity = std::max<size_t>(8, current);
    while (count > capacity - capacity / 4) {
        if (capacity > maximum / 2)
            throw std::length_error("map key capacity overflow");
        capacity *= 2;
    }
    return capacity;
}

size_t free_slot(std::span<const uint32_t> hashes, uint32_t hash) noexcept {
    const auto mask = hashes.size() - 1;
    auto index = hash & mask;
    while (hashes[index])
        index = (index + 1) & mask;
    return index;
}

bool empty_map_key(View record) noexcept {
    // Both bytes set to 0xff encode a NaN in X, excluded from map keys.
    return record[2] == 0xff && record[3] == 0xff;
}
} // namespace
size_t frame_size(View f) {
    check(f.size() >= header_size && f[0] == 'C' && f[1] == 'L' &&
              f[2] == 'D' && f[3] == 1 && f[4] <= compact_rounded_map &&
              (f[5] == 0 || (f[4] == millimeter && f[5] == 1)) && !f[6] &&
              !f[7],
          "bad frame header");
    unsigned stride = read32(f, 8), n = read32(f, 12), k = read32(f, 16),
             bytes = read32(f, 20);
    if (f[4] == morton_map) {
        check(stride == map_stride && n && n == k && n <= limit / map_stride &&
                  bytes <= ZSTD_compressBound(morton_origin_bytes +
                                               morton_max_point_bytes * n),
              "invalid Morton frame dimensions");
        return header_size + bytes;
    }
    if (f[4] == rounded_map) {
        constexpr auto subframe_overhead = rounded_prefix_size + 2 * header_size;
        check(stride == map_stride && n && n == k && n <= limit / map_stride &&
                  bytes >= rounded_prefix_size + header_size &&
                  bytes <= subframe_overhead +
                               2 * ZSTD_compressBound(size_t(n) * (map_stride + 1)),
              "invalid rounded map frame dimensions");
        return header_size + bytes;
    }
    if (f[4] == compact_rounded_map) {
        check(stride == map_stride && n && n == k && n <= limit / map_stride &&
                  bytes && bytes <= ZSTD_compressBound(compact_rounded_maximum(n)),
              "invalid compact rounded map frame dimensions");
        return header_size + bytes;
    }
    check(stride >= 12 && stride <= 4096 && n <= limit / stride && k <= n &&
              (f[4] == dedup ? n - k <= n / 5 : k == n) &&
              bytes <= ZSTD_compressBound(size_t(k) * stride +
                                          (f[5] ? (k + 7) / 8 : 0)),
          "invalid frame dimensions");
    return header_size + bytes;
}
std::string RawCodec::name() const { return "raw"; }
Bytes RawCodec::encode(Block b) const { return pack(b, raw); }
Decoded RawCodec::decode(View f) const { return unpack(f, raw); }
std::string ZstdCodec::name() const { return "zstd"; }
Bytes ZstdCodec::encode(Block b) const { return pack(b, zstd); }
Decoded ZstdCodec::decode(View f) const { return unpack(f, zstd); }
std::string DeltaCodec::name() const { return "delta"; }
Bytes DeltaCodec::encode(Block b) const { return pack(b, delta); }
Decoded DeltaCodec::decode(View f) const { return unpack(f, delta); }
std::string MillimeterCodec::name() const { return "millimeter"; }
Bytes MillimeterCodec::encode(Block b) const { return pack(b, millimeter); }
Decoded MillimeterCodec::decode(View f) const { return unpack(f, millimeter); }
std::string DedupCodec::name() const { return "dedup"; }
Bytes DedupCodec::encode(Block b) const { return pack(b, dedup); }
Decoded DedupCodec::decode(View f) const { return unpack(f, dedup); }

size_t MapUpdateEncoder::Hash::operator()(const Record &point) const noexcept {
    return std::hash<std::string_view>{}(
        {reinterpret_cast<const char *>(point.data()), point.size()});
}

MapUpdateEncoder::MapUpdateEncoder(MapPacking packing, uint32_t grid_mm)
    : packing(packing), grid_mm(grid_mm) {
    check(grid_mm <= grid_limit && (!grid_mm || packing == MapPacking::morton),
          "invalid map grid step");
}

size_t MapUpdateEncoder::shard_index(size_t hash) noexcept {
    return hash >> (std::numeric_limits<size_t>::digits - shard_bits);
}

size_t MapUpdateEncoder::slot(std::span<const Record> table, const Record &point,
                              size_t hash) noexcept {
    const auto mask = table.size() - 1;
    auto index = hash & mask;
    while (!empty_map_key(table[index]) && table[index] != point)
        index = (index + 1) & mask;
    return index;
}

void MapUpdateEncoder::reserve_points(Shard &shard, size_t count) {
    auto &records = shard.records;
    const auto capacity = table_capacity(records.size(), records.max_size(), count);
    if (capacity == records.size())
        return;
    Record empty;
    empty.fill(0xff);
    std::vector<Record> grown(capacity, empty);
    for (const auto &point : records) {
        if (point != empty)
            grown[slot(grown, point, Hash{}(point))] = point;
    }
    records.swap(grown);
}

uint32_t MapUpdateEncoder::representative_hash(size_t hash) noexcept {
    const auto fingerprint = uint32_t(hash);
    return fingerprint ? fingerprint : 1;
}

size_t MapUpdateEncoder::representative_shard(uint32_t hash) noexcept {
    return hash >> (32 - shard_bits);
}

size_t MapUpdateEncoder::representative_slot(const RepresentativeShard &shard,
                                             const Record &center,
                                             uint32_t hash) const noexcept {
    const auto mask = shard.hashes.size() - 1;
    auto index = hash & mask;
    while (shard.hashes[index]) {
        if (shard.hashes[index] == hash) {
            Record reconstructed;
            if (grid_center(shard.originals[index], int32_t(grid_mm), reconstructed) &&
                reconstructed == center)
                break;
        }
        index = (index + 1) & mask;
    }
    return index;
}

void MapUpdateEncoder::reserve_representatives(RepresentativeShard &shard,
                                                size_t count) {
    const auto capacity = table_capacity(shard.hashes.size(),
                                         std::min(shard.hashes.max_size(),
                                                  shard.originals.max_size()), count);
    if (capacity == shard.hashes.size())
        return;
    std::vector<uint32_t> hashes(capacity);
    std::vector<Record> originals(capacity);
    for (size_t old = 0; old < shard.hashes.size(); ++old) {
        const auto hash = shard.hashes[old];
        if (hash) {
            const auto index = free_slot(hashes, hash);
            hashes[index] = hash;
            originals[index] = shard.originals[old];
        }
    }
    shard.hashes.swap(hashes);
    shard.originals.swap(originals);
}

void MapUpdateEncoder::erase_representative(const Record &center) noexcept {
    const auto hash = representative_hash(Hash{}(center));
    auto &shard = representatives[representative_shard(hash)];
    if (shard.hashes.empty())
        return;
    auto hole = representative_slot(shard, center, hash);
    if (!shard.hashes[hole])
        return;
    const auto mask = shard.hashes.size() - 1;
    for (auto next = (hole + 1) & mask; shard.hashes[next]; next = (next + 1) & mask) {
        const auto home = shard.hashes[next] & mask;
        // Close only holes on the next key's probe path, including wraparound.
        if (((hole - home) & mask) < ((next - home) & mask)) {
            shard.hashes[hole] = shard.hashes[next];
            shard.originals[hole] = shard.originals[next];
            hole = next;
        }
    }
    shard.hashes[hole] = 0;
    --shard.count;
}

Bytes MapUpdateEncoder::encode(Block block) {
    check((block.stride == record_size || block.stride == 19) &&
              block.records.size() <= limit &&
              block.records.size() % block.stride == 0,
          "expected packed XYZ+tag or Livox records");
    const size_t tag_offset = block.stride == 19 ? 17 : 12;
    Shard pending;
    std::array<size_t, 1 << shard_bits> additional{};
    std::unordered_map<Record, Record, Hash> new_representatives;
    std::vector<Record> resolved;
    Bytes updates, exceptions;
    auto append = [](Bytes &out, const Record &point) {
        out.insert(out.end(), point.begin(), point.end());
    };
    auto contains = [](const Shard &shard, const Record &point, size_t hash) {
        const auto &records = shard.records;
        return !records.empty() && records[slot(records, point, hash)] == point;
    };
    for (size_t pos = 0; pos < block.records.size(); pos += block.stride) {
        auto row = block.records.subspan(pos, block.stride);
        Record original;
        std::copy_n(row.begin(), 12, original.begin());
        original[12] = row[tag_offset];
        auto key = original;
        for (size_t axis = 0; axis < 12; axis += 4) {
            auto bits = read32(row, axis);
            check(std::isfinite(std::bit_cast<float>(bits)),
                  "nonfinite XYZ in map input");
            // +0 and -0 denote the same position; transmit the first sample.
            if (bits == 0x80000000u)
                key[axis + 3] = 0;
        }
        const auto hash = Hash{}(key);
        const auto index = shard_index(hash);
        if (contains(seen[index], key, hash))
            continue;
        const auto capacity = pending.records.size();
        auto entry = capacity ? slot(pending.records, key, hash) : 0;
        if (capacity && pending.records[entry] == key)
            continue;
        reserve_points(pending, pending.count + 1);
        if (pending.records.size() != capacity)
            entry = slot(pending.records, key, hash);
        pending.records[entry] = key;
        ++pending.count;
        ++additional[index];
        if (!grid_mm) {
            append(updates, original);
            continue;
        }

        Record center;
        if (!grid_center(key, int32_t(grid_mm), center)) {
            append(exceptions, original);
            continue;
        }
        const auto current = new_representatives.find(center);
        const auto full_hash = Hash{}(center);
        const auto center_hash = representative_hash(full_hash);
        const auto &shard = representatives[representative_shard(center_hash)];
        const Record *previous = nullptr;
        if (!shard.hashes.empty()) {
            const auto index = representative_slot(shard, center, center_hash);
            if (shard.hashes[index])
                previous = &shard.originals[index];
        }
        if (key == center) {
            // The center may have been used for an earlier point. Emit that
            // point's original position so the map now contains both positions.
            if (current != new_representatives.end()) {
                append(exceptions, current->second);
                new_representatives.erase(current);
            } else if (previous) {
                append(exceptions, *previous);
                resolved.push_back(center);
            } else {
                append(updates, center);
            }
        } else if (current != new_representatives.end() || previous ||
                   contains(pending, center, full_hash) ||
                   contains(seen[shard_index(full_hash)], center, full_hash)) {
            append(exceptions, original);
        } else {
            new_representatives.emplace(center, original);
            append(updates, center);
        }
    }
    if (!pending.count)
        return {};

    // Publish the new keys only after successful validation and compression.
    Bytes frame;
    if (grid_mm)
        frame = pack_rounded_map(updates, exceptions, grid_mm);
    else if (packing == MapPacking::morton)
        frame = pack_morton_map(updates);
    if (frame.empty())
        frame = MillimeterCodec{}.encode({updates, record_size});
    // Independent shards avoid temporarily doubling the whole table on growth.
    for (size_t index = 0; index < seen.size(); ++index) {
        auto &shard = seen[index];
        if (shard.records.empty())
            shard.count = 0;
        reserve_points(shard, shard.count + additional[index]);
    }
    if (!new_representatives.empty()) {
        std::array<size_t, 1 << shard_bits> counts{};
        for (const auto &entry : new_representatives)
            ++counts[representative_shard(representative_hash(Hash{}(entry.first)))];
        for (size_t i = 0; i < counts.size(); ++i) {
            auto &shard = representatives[i];
            if (shard.hashes.empty())
                shard.count = 0;
            reserve_representatives(shard, shard.count + counts[i]);
        }
    }
    for (const auto &point : pending.records) {
        if (empty_map_key(point))
            continue;
        const auto hash = Hash{}(point);
        auto &shard = seen[shard_index(hash)];
        shard.records[slot(shard.records, point, hash)] = point;
        ++shard.count;
    }
    for (const auto &[center, original] : new_representatives) {
        const auto hash = representative_hash(Hash{}(center));
        auto &shard = representatives[representative_shard(hash)];
        const auto index = free_slot(shard.hashes, hash);
        shard.hashes[index] = hash;
        shard.originals[index] = original;
        ++shard.count;
    }
    for (const auto &center : resolved)
        erase_representative(center);
    return frame;
}

Decoded decode_map_update(View frame) {
    check(frame_size(frame) == frame.size() &&
              read32(frame, 8) == MapUpdateEncoder::record_size,
          "invalid map frame layout");
    if (frame[4] == rounded_map)
        return unpack_rounded_map(frame);
    if (frame[4] == compact_rounded_map)
        return unpack_compact_rounded_map(frame);
    if (frame[4] == morton_map)
        return unpack_morton_map(frame);
    return MillimeterCodec{}.decode(frame);
}
} // namespace cloudbench
