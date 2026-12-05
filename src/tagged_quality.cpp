#include "cloudbench/cloudbench.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace cloudbench {
namespace {
using Id = uint32_t;
constexpr auto unmatched = std::numeric_limits<Id>::max();
using Candidate = std::pair<double, Id>;

struct TaggedPoint {
    std::array<float, 3> xyz;
    uint8_t tag;
    auto operator<=>(const TaggedPoint &) const = default;
};

size_t point_count(uintmax_t size, uint32_t stride) {
    if ((stride != 13 && stride != 19) || size % stride || size / stride > unmatched)
        throw std::invalid_argument("invalid tagged map record layout");
    return static_cast<size_t>(size / stride);
}

void append_points(Block block, std::vector<TaggedPoint> &result) {
    const auto tag_offset = block.stride == 19 ? 17u : 12u;
    for (size_t offset = 0; offset < block.records.size(); offset += block.stride) {
        TaggedPoint point{{}, block.records[offset + tag_offset]};
        for (size_t axis = 0; axis < 3; ++axis) {
            uint32_t bits = 0;
            for (size_t byte = 0; byte < 4; ++byte)
                bits |= uint32_t(block.records[offset + axis * 4 + byte]) << (8 * byte);
            point.xyz[axis] = std::bit_cast<float>(bits);
            if (!std::isfinite(point.xyz[axis]))
                throw std::invalid_argument("nonfinite XYZ in tagged map");
        }
        result.push_back(point);
    }
}

std::vector<TaggedPoint> points(Block block) {
    std::vector<TaggedPoint> result;
    result.reserve(point_count(block.records.size(), block.stride));
    append_points(block, result);
    return result;
}

std::vector<TaggedPoint> points_from_file(const std::filesystem::path &path, uint32_t stride) {
    point_count(0, stride);
    std::ifstream input(path, std::ios::binary);
    if (!input)
        throw std::runtime_error("cannot open tagged map: " + path.string());
    std::vector<TaggedPoint> result;
    std::error_code size_error;
    const auto size = std::filesystem::file_size(path, size_error);
    if (!size_error)
        result.reserve(point_count(size, stride));
    std::array<uint8_t, 64 * 1024> buffer;
    const auto chunk = static_cast<std::streamsize>(buffer.size() / stride * stride);
    while (input) {
        input.read(reinterpret_cast<char *>(buffer.data()), chunk);
        if (input.bad() || (input.fail() && !input.eof()))
            throw std::runtime_error("cannot read tagged map: " + path.string());
        const auto read = static_cast<size_t>(input.gcount());
        if (point_count(read, stride) > unmatched - result.size())
            throw std::invalid_argument("too many points in tagged map");
        append_points({View(buffer).first(read), stride}, result);
    }
    return result;
}

double distance_squared(const TaggedPoint &a, const TaggedPoint &b) {
    double result = 0;
    for (size_t axis = 0; axis < 3; ++axis) {
        const auto d = double(a.xyz[axis]) - b.xyz[axis];
        result += d * d;
    }
    return result;
}

class TaggedIndex {
    static constexpr size_t leaf_size = 16;
    const std::vector<TaggedPoint> &positions;
    std::vector<Id> order;
    std::array<size_t, 257> bounds{};

    void build(size_t left, size_t right, unsigned axis) {
        if (right - left <= leaf_size)
            return;
        const auto middle = left + (right - left) / 2;
        std::nth_element(order.begin() + left, order.begin() + middle, order.begin() + right,
                         [&](Id a, Id b) { return positions[a].xyz[axis] < positions[b].xyz[axis]; });
        const auto next = (axis + 1) % 3;
        build(left, middle, next);
        build(middle + 1, right, next);
    }

    void search(size_t left, size_t right, unsigned axis, const TaggedPoint &query,
                double limit, std::vector<Candidate> &found) const {
        if (right - left <= leaf_size) {
            for (size_t offset = left; offset < right; ++offset) {
                const auto id = order[offset];
                const auto distance = distance_squared(query, positions[id]);
                if (distance <= limit)
                    found.emplace_back(distance, id);
            }
            return;
        }
        const auto middle = left + (right - left) / 2;
        const auto id = order[middle];
        const auto &point = positions[id];
        const auto split = double(query.xyz[axis]) - point.xyz[axis];
        const auto next = (axis + 1) % 3;
        if (split * split <= limit) {
            const auto distance = distance_squared(query, point);
            if (distance <= limit)
                found.emplace_back(distance, id);
            search(left, middle, next, query, limit, found);
            search(middle + 1, right, next, query, limit, found);
        } else if (split < 0) {
            search(left, middle, next, query, limit, found);
        } else {
            search(middle + 1, right, next, query, limit, found);
        }
    }

  public:
    explicit TaggedIndex(const std::vector<TaggedPoint> &positions)
        : positions(positions), order(positions.size()) {
        for (const auto &point : positions)
            ++bounds[point.tag + 1];
        std::partial_sum(bounds.begin(), bounds.end(), bounds.begin());
        auto next = bounds;
        for (size_t id = 0; id < positions.size(); ++id)
            order[next[positions[id].tag]++] = static_cast<Id>(id);
        for (size_t tag = 0; tag < 256; ++tag)
            build(bounds[tag], bounds[tag + 1], 0);
    }

    void candidates(const TaggedPoint &point, double limit, std::vector<Candidate> &found) const {
        found.clear();
        search(bounds[point.tag], bounds[point.tag + 1], 0, point, limit, found);
        std::sort(found.begin(), found.end());
    }
};

size_t duplicates(const std::vector<TaggedPoint> &ordered) {
    size_t count = 0;
    for (size_t i = 1; i < ordered.size(); ++i)
        count += ordered[i - 1] == ordered[i];
    return count;
}

void exact_matches(const std::vector<TaggedPoint> &reference,
                   const std::vector<TaggedPoint> &received,
                   TaggedMapMetrics &result) {
    auto a = reference.begin(), b = received.begin();
    while (a != reference.end() && b != received.end()) {
        if (*a < *b) {
            ++a;
        } else if (*b < *a) {
            ++b;
        } else {
            ++result.matched;
            ++a;
            ++b;
        }
    }
}

void spatial_matches(const std::vector<TaggedPoint> &reference,
                     const std::vector<TaggedPoint> &received, double limit,
                     TaggedMapMetrics &result) {
    const TaggedIndex index(received);
    struct Visit {
        Id reference;
        Id owned;
    };
    std::vector<Id> owners(received.size(), unmatched);
    std::vector<bool> saturated(received.size());
    std::unordered_map<Id, size_t> parents;
    std::vector<Visit> queue;
    std::vector<Candidate> candidates;
    for (size_t start = 0; start < reference.size(); ++start) {
        const auto root = static_cast<Id>(start);
        index.candidates(reference[root], limit, candidates);
        if (candidates.empty())
            continue;
        const auto direct = std::find_if(candidates.begin(), candidates.end(), [&](const Candidate &c) {
            return owners[c.second] == unmatched;
        });
        if (direct != candidates.end()) {
            owners[direct->second] = root;
            continue;
        }

        // Only a contested match needs an augmenting path. The path stores
        // the old assignment for each owner it visits.
        queue.assign(1, {root, unmatched});
        parents.clear();
        Id free = unmatched;
        for (size_t step = 0; step < queue.size() && free == unmatched; ++step) {
            if (step)
                index.candidates(reference[queue[step].reference], limit, candidates);
            for (const auto &[distance, other] : candidates) {
                if (saturated[other] || !parents.try_emplace(other, step).second)
                    continue;
                if (owners[other] == unmatched) {
                    free = other;
                    break;
                }
                queue.push_back({owners[other], other});
            }
        }
        if (free == unmatched) {
            // Every reachable target is already owned within this component.
            // A later augmenting path cannot pass through it to a free target.
            for (const auto &entry : parents)
                saturated[entry.first] = true;
        }
        while (free != unmatched) {
            const auto &visit = queue[parents.at(free)];
            owners[free] = visit.reference;
            free = visit.owned;
        }
    }

    long double sum = 0;
    for (size_t i = 0; i < received.size(); ++i) {
        if (owners[i] == unmatched)
            continue;
        ++result.matched;
        const auto distance = distance_squared(reference[owners[i]], received[i]);
        result.shifted += distance > 0;
        sum += distance;
        result.max_shift_m = std::max(result.max_shift_m, distance);
    }
    if (result.matched)
        result.matched_rmse_m = std::sqrt(sum / result.matched);
    result.max_shift_m = std::sqrt(result.max_shift_m);
}

void check_tolerance(double tolerance) {
    if (!std::isfinite(tolerance) || tolerance < 0)
        throw std::invalid_argument("tolerance must be finite and nonnegative");
}

TaggedMapMetrics compare_points(std::vector<TaggedPoint> expected, std::vector<TaggedPoint> actual,
                                double tolerance) {
    // Stable geometry order keeps assignment metrics independent of the wire
    // order and makes duplicate counting a linear pass.
    std::sort(expected.begin(), expected.end());
    std::sort(actual.begin(), actual.end());
    TaggedMapMetrics result{expected.size(), actual.size()};
    result.reference_duplicates = duplicates(expected);
    result.received_duplicates = duplicates(actual);
    if (tolerance < std::numeric_limits<float>::denorm_min()) {
        exact_matches(expected, actual, result);
    } else if (!expected.empty() && !actual.empty()) {
        spatial_matches(expected, actual, tolerance * tolerance, result);
    }
    result.missing = result.reference - result.matched;
    result.extra = result.received - result.matched;
    return result;
}
} // namespace

TaggedMapMetrics compare_tagged_map(Block reference, Block received, double tolerance) {
    check_tolerance(tolerance);
    auto expected = points(reference);
    return compare_points(std::move(expected), points(received), tolerance);
}

TaggedMapMetrics compare_tagged_map_files(const std::filesystem::path &reference,
                                         const std::filesystem::path &received, double tolerance,
                                         uint32_t reference_stride, uint32_t received_stride) {
    check_tolerance(tolerance);
    auto expected = points_from_file(reference, reference_stride);
    return compare_points(std::move(expected), points_from_file(received, received_stride), tolerance);
}
} // namespace cloudbench
