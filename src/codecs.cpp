#include "cloudbench/cloudbench.hpp"
#include <algorithm>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <zstd.h>

namespace cloudbench {
namespace {
constexpr unsigned header_size = 24;
constexpr unsigned limit = 64 * 1024 * 1024;
enum Method : std::uint8_t { raw, zstd, delta, dedup, millimeter, livox_ray };
bool grid_method(unsigned method) { return method == millimeter || method == livox_ray; }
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
void put32(Bytes &dst, size_t off, uint32_t value) {
    for (unsigned j = 0; j < 4; ++j)
        dst[off + j] = value >> (8 * j);
}
constexpr int32_t grid_limit = 1 << 28;
constexpr uint32_t zero_return = 0x80000000u;
float from_mm(int32_t v) { return static_cast<float>(v / 1000.0); }

using GridPoint = std::array<int32_t, 3>;
int dominant_axis(const GridPoint &point) {
    int axis = 0;
    for (int j = 1; j < 3; ++j)
        if (std::abs(point[j]) > std::abs(point[axis]))
            axis = j;
    return axis;
}

// Each laser has a smooth change of direction even when the range jumps.
// Predict two components from the first decoded component in fixed point.
struct RayHistory {
    GridPoint previous{}, older{};
    size_t previous_row{}, older_row{};
    bool initialized{}, have_pair{};

    int32_t project(int axis, int j, int32_t primary, size_t row) const {
        if (!initialized)
            return 0;
        constexpr int64_t scale = 1 << 20;
        auto slope = int64_t(previous[j]) * scale / previous[axis];
        auto gap = static_cast<int64_t>(row - previous_row);
        auto previous_gap = static_cast<int64_t>(previous_row - older_row);
        if (have_pair && gap <= 4 * previous_gap &&
            int64_t(older[axis]) * previous[axis] > 0 &&
            std::abs(older[axis]) >= std::abs(older[dominant_axis(older)]) / 2) {
            auto change = slope - int64_t(older[j]) * scale / older[axis];
            if (std::abs(change) < scale / 4)
                slope += change * gap / previous_gap;
        }
        return static_cast<int32_t>(std::clamp<int64_t>(
            int64_t(primary) * slope / scale, -grid_limit, grid_limit));
    }

    GridPoint transform(GridPoint input, size_t row, bool inverse) {
        GridPoint position = input, residual = input;
        int axis = dominant_axis(previous);
        for (int slot = 0; slot < 3; ++slot) {
            int j = (axis + slot) % 3;
            auto prediction = slot == 0 ? previous[axis] : project(axis, j, position[axis], row);
            if (inverse) {
                int64_t value = int64_t(prediction) + residual[slot];
                check(value >= -grid_limit && value <= grid_limit, "invalid ray coordinate");
                position[j] = static_cast<int32_t>(value);
            } else {
                residual[slot] = position[j] - prediction;
            }
        }
        check(position != GridPoint{}, "unexpected zero ray");
        older = previous;
        previous = position;
        older_row = previous_row;
        previous_row = row;
        have_pair = initialized;
        initialized = true;
        return inverse ? position : residual;
    }
};

// Return false on the first coordinate that cannot be represented bit-exactly.
bool millimeters(View records, unsigned stride, Bytes &out, bool inverse, Method method) {
    out.assign(records.begin(), records.end());
    const bool use_rays = method == livox_ray && stride == 19;
    std::vector<RayHistory> lasers(use_rays ? 256 : 0);
    GridPoint previous{};
    uint32_t prev_word = 0, prev_diff = 0;
    for (size_t row = 0, pos = 0; pos < records.size(); ++row, pos += stride) {
        GridPoint xyz{};
        bool empty = true;
        for (size_t axis = 0; axis < 3; ++axis) {
            uint32_t bits = read32(records, pos + axis * 4);
            if (inverse) {
                if (axis == 0 && bits == zero_return)
                    break;
                xyz[axis] = std::bit_cast<int32_t>(bits);
                if (!use_rays) {
                    xyz[axis] = std::bit_cast<int32_t>(uint32_t(previous[axis]) + bits);
                    check(xyz[axis] >= -grid_limit && xyz[axis] <= grid_limit,
                          "invalid grid coordinate");
                }
                empty = false;
            } else {
                float v = std::bit_cast<float>(bits);
                double mm = double(v) * 1000.;
                if (!(std::abs(mm) <= grid_limit))
                    return false;
                xyz[axis] = static_cast<int32_t>(std::round(mm));
                if (std::bit_cast<uint32_t>(from_mm(xyz[axis])) != bits)
                    return false;
                if (xyz[axis] != 0)
                    empty = false;
            }
        }
        if (use_rays && !empty)
            xyz = lasers[records[pos + 18]].transform(xyz, row, inverse);
        for (size_t axis = 0; axis < 3; ++axis) {
            uint32_t word;
            if (inverse)
                word = std::bit_cast<uint32_t>(from_mm(xyz[axis]));
            else if (empty)
                word = axis == 0 ? zero_return : 0;
            else if (use_rays)
                word = uint32_t(xyz[axis]);
            else
                word = uint32_t(xyz[axis]) - uint32_t(previous[axis]);
            put32(out, pos + axis * 4, word);
        }
        if (!empty && !use_rays)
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
        grid_method(method) && millimeters(data, b.stride, grid, false, method);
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
        (method == delta || method == dedup || grid_method(method))) {
        lanes = transform(data, b.stride, false);
        data = lanes;
    }
    if (method != raw) {
        compressed.resize(ZSTD_compressBound(data.size()));
        compressed.resize(zcheck(
            ZSTD_compress(compressed.data(), compressed.size(), data.data(),
                          data.size(), grid_method(method) ? 9 : 1)));
        data = compressed;
    }
    Bytes frame = {'C', 'L', 'D', 1, method, static_cast<uint8_t>(on_grid),
                   0,   0};
    frame.reserve(header_size + data.size());
    append32(frame, b.stride);
    append32(frame, b.records.size() / b.stride);
    append32(frame, count);
    append32(frame, data.size());
    frame.insert(frame.end(), data.begin(), data.end());
    return frame;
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
            (method == delta || method == dedup || grid_method(method)))
            data = transform(data, stride, true);
        if (frame[5]) {
            data = grid_lanes(data, stride, kept, true);
            Bytes restored;
            millimeters(data, stride, restored, true, method);
            data = std::move(restored);
        }
    }
    return {std::move(data), stride, count};
}
} // namespace
size_t frame_size(View f) {
    check(f.size() >= header_size && f[0] == 'C' && f[1] == 'L' &&
              f[2] == 'D' && f[3] == 1 && f[4] <= livox_ray &&
              (f[5] == 0 || (grid_method(f[4]) && f[5] == 1)) && !f[6] &&
              !f[7],
          "bad frame header");
    unsigned stride = read32(f, 8), n = read32(f, 12), k = read32(f, 16),
             bytes = read32(f, 20);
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
std::string LivoxRayCodec::name() const { return "livox-ray"; }
Bytes LivoxRayCodec::encode(Block b) const { return pack(b, livox_ray); }
Decoded LivoxRayCodec::decode(View f) const { return unpack(f, livox_ray); }
std::string DedupCodec::name() const { return "dedup"; }
Bytes DedupCodec::encode(Block b) const { return pack(b, dedup); }
Decoded DedupCodec::decode(View f) const { return unpack(f, dedup); }
} // namespace cloudbench
