#include "cloudbench/revisit.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace cloudbench {
namespace {
constexpr uint32_t first_claim = 1;
constexpr uint32_t shared_claim = 2;
constexpr uint32_t exact_claim = 3;
constexpr uint32_t claim_mask = 3;
// Low eight bits store the tag, then six bits for the bucket count.
constexpr uint32_t bucket_limit = 32;
constexpr uint32_t bucket_increment = 1u << 8;
constexpr uint32_t bucket_count_mask = 0x3f00;
using Offset = std::array<double, 3>;

uint32_t read32(View row, size_t offset) {
    uint32_t bits = 0;
    for (unsigned byte = 0; byte < 4; ++byte)
        bits |= uint32_t(row[offset + byte]) << (8 * byte);
    return bits;
}

uint64_t spatial_hash(uint32_t x, uint32_t y, uint32_t z, uint8_t tag) noexcept {
    uint64_t hash = x * 0x9e3779b185ebca87ULL ^ y * 0xc2b2ae3d27d4eb4fULL ^
                    z * 0x165667b19e3779f9ULL ^ tag * 0x85ebca779e3779b1ULL;
    hash = (hash ^ (hash >> 29)) * 0x94d049bb133111ebULL;
    return hash ^ (hash >> 32);
}

void append_tagged(Bytes &output, View row, size_t tag_offset) {
    output.insert(output.end(), row.begin(), row.begin() + 12);
    output.push_back(row[tag_offset]);
}

void check_position(View row) {
    for (size_t axis = 0; axis < 3; ++axis)
        if (!std::isfinite(std::bit_cast<float>(read32(row, axis * 4))))
            throw std::invalid_argument("nonfinite XYZ in registered scan");
}

double norm_squared(const Offset &offset) {
    return offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2];
}

double residual_squared(const Offset &observed, const Offset &shift) {
    return norm_squared({observed[0] - shift[0], observed[1] - shift[1], observed[2] - shift[2]});
}

} // namespace

RevisitEncoder::RevisitEncoder(uint32_t radius_mm, uint32_t grid_mm, bool align_scans,
                               uint32_t alignment_range_mm)
    : RevisitEncoder(radius_mm, grid_mm, align_scans, alignment_range_mm, MapPacking::morton) {}

RevisitEncoder::RevisitEncoder(uint32_t radius_mm, uint32_t grid_mm, bool align_scans,
                               uint32_t alignment_range_mm, MapPacking packing)
    : RevisitEncoder(radius_mm, grid_mm, align_scans, alignment_range_mm, packing, false) {}

RevisitEncoder::RevisitEncoder(uint32_t radius_mm, uint32_t grid_mm, bool align_scans,
                               uint32_t alignment_range_mm, MapPacking packing, bool align_yaw)
    : encoder(packing, grid_mm), radius(radius_mm / 1000.0),
      alignment_range(alignment_range_mm ? alignment_range_mm / 1000.0 : radius),
      cell_width(2 * alignment_range), align_scans(align_scans), align_yaw(align_yaw) {
    if (align_scans && !radius)
        throw std::invalid_argument("scan alignment needs a positive revisit radius");
    if (alignment_range_mm && (!align_scans || alignment_range_mm < radius_mm))
        throw std::invalid_argument("alignment range needs alignment and must cover the revisit radius");
    if (align_yaw && !align_scans)
        throw std::invalid_argument("yaw fitting requires scan alignment");
}

uint64_t RevisitEncoder::cell_hash(const Cell &cell) noexcept {
    return spatial_hash(uint32_t(cell.xyz[0]), uint32_t(cell.xyz[1]), uint32_t(cell.xyz[2]), cell.tag);
}

size_t RevisitEncoder::shard_for(uint64_t hash) noexcept {
    return hash >> (64 - shard_bits);
}

uint32_t RevisitEncoder::signature(const Cell &cell, uint64_t hash) noexcept {
    return (static_cast<uint32_t>(hash ^ (hash >> 32)) & ~(0xffu | bucket_count_mask)) | cell.tag;
}

uint32_t RevisitEncoder::Bucket::count() const noexcept {
    return (signature & bucket_count_mask) / bucket_increment;
}

size_t RevisitEncoder::slot(std::span<const Bucket> buckets, const Cell &cell,
                           uint64_t hash) const noexcept {
    const auto mask = buckets.size() - 1;
    const auto key = signature(cell, hash);
    auto index = static_cast<size_t>(hash) & mask;
    while (buckets[index].head != no_entry) {
        const auto &bucket = buckets[index];
        // A signature selects possible hits. Compare full cell coordinates
        // from the head so even identical signatures stay distinct.
        if ((bucket.signature & ~bucket_count_mask) == key &&
            cell_for(installed[bucket.head].xyz, cell.tag) == cell)
            break;
        index = (index + 1) & mask;
    }
    return index;
}

void RevisitEncoder::reserve_cells(Shard &shard, size_t required) {
    if (required <= shard.buckets.size() * 7 / 10)
        return;
    auto capacity = std::max<size_t>(16, std::bit_ceil(required + required / 2));
    while (required > capacity * 7 / 10)
        capacity *= 2;
    std::vector<Bucket> buckets(capacity);
    for (const auto &bucket : shard.buckets) {
        if (bucket.head == no_entry)
            continue;
        const auto cell = *cell_for(installed[bucket.head].xyz, uint8_t(bucket.signature));
        buckets[slot(buckets, cell, cell_hash(cell))] = bucket;
    }
    shard.buckets.swap(buckets);
}

const RevisitEncoder::Bucket *RevisitEncoder::find_cell(const Cell &cell) const noexcept {
    const auto hash = cell_hash(cell);
    const auto &buckets = cells[shard_for(hash)].buckets;
    if (buckets.empty())
        return nullptr;
    const auto &bucket = buckets[slot(buckets, cell, hash)];
    return bucket.head == no_entry ? nullptr : &bucket;
}

std::optional<RevisitEncoder::Cell>
RevisitEncoder::cell_for(const Position &xyz, uint8_t tag) const noexcept {
    Cell cell{{}, tag};
    for (size_t axis = 0; axis < 3; ++axis) {
        const auto coordinate = std::floor(xyz[axis] / cell_width);
        // Leave room for both adjacent cells without overflowing the index.
        if (coordinate < std::numeric_limits<int32_t>::min() + 2.0 ||
            coordinate > std::numeric_limits<int32_t>::max() - 2.0)
            return std::nullopt;
        cell.xyz[axis] = static_cast<int32_t>(coordinate);
    }
    return cell;
}

void RevisitEncoder::queue_scan(Block scan) {
    constexpr auto packed_stride = MapUpdateEncoder::record_size;
    if ((scan.stride != MapUpdateEncoder::record_size && scan.stride != 19) ||
        scan.records.size() > max_update_bytes || scan.records.size() % scan.stride)
        throw std::invalid_argument("expected a complete registered scan");
    if (scan.records.empty())
        return;
    const auto tag_offset = scan.stride == 19 ? 17u : 12u;
    const auto count = scan.records.size() / scan.stride;
    const auto largest_update = count * packed_stride;
    if (largest_update > max_update_bytes - pending.size())
        throw std::length_error("flush queued map updates before adding this scan");
    if (!radius) {
        for (size_t offset = 0; offset < scan.records.size(); offset += scan.stride)
            check_position(scan.records.subspan(offset, scan.stride));
        if (pending.size() + largest_update > pending.capacity())
            pending.reserve(std::max(pending.size() + largest_update, pending.capacity() * 2));
        for (size_t offset = 0; offset < scan.records.size(); offset += scan.stride)
            append_tagged(pending, scan.records.subspan(offset, scan.stride), tag_offset);
        return;
    }

    struct Observation {
        Position xyz;
        std::optional<Cell> cell;
        // The bucket remains valid until the scan starts publishing new points.
        const Bucket *home;
        uint32_t offset;
        Id candidate = no_entry;
        uint8_t cell_count = 0;
        bool index_update = false;
        bool exact = false;
    };
    std::vector<Observation> points;
    points.reserve(count);
    std::vector<Id> scan_slots;
    const auto scan_capacity = std::bit_ceil(count + count / 2);
    const auto scan_mask = scan_capacity - 1;
    // Keep two bits per entry for this scan's claim, stamped with its epoch.
    scan_epoch += claim_mask + 1;
    if (scan_epoch == 0) {
        for (auto &entry : installed)
            entry.claim = 0;
        scan_epoch = claim_mask + 1;
    }

    // Exact co-visible observations claim their old points before fuzzy matching.
    for (size_t offset = 0; offset < scan.records.size(); offset += scan.stride) {
        View row = scan.records.subspan(offset, scan.stride);
        Position xyz;
        std::array<uint32_t, 3> key;
        const auto tag = row[tag_offset];
        for (size_t axis = 0; axis < 3; ++axis) {
            const auto bits = read32(row, axis * 4);
            xyz[axis] = std::bit_cast<float>(bits);
            if (!std::isfinite(xyz[axis]))
                throw std::invalid_argument("nonfinite XYZ in registered scan");
            key[axis] = xyz[axis] == 0 ? 0 : bits;
        }
        const auto cell = cell_for(xyz, tag);
        const auto *bucket = cell ? find_cell(*cell) : nullptr;
        Observation point{xyz, cell, bucket, static_cast<uint32_t>(offset)};
        if (bucket) {
            for (auto id = bucket->head; id != no_entry; id = installed[id].next) {
                if (installed[id].xyz == xyz) {
                    point.candidate = id;
                    point.exact = true;
                    break;
                }
            }
        }
        if (point.exact) {
            // The installed point's claim also deduplicates exact repeats
            // within this scan. Keep the first occurrence for alignment.
            auto &claim = installed[point.candidate].claim;
            if (claim == (scan_epoch | exact_claim))
                continue;
            claim = scan_epoch | exact_claim;
        } else {
            if (scan_slots.empty())
                scan_slots.assign(scan_capacity, no_entry);
            auto index = static_cast<size_t>(spatial_hash(key[0], key[1], key[2], tag)) & scan_mask;
            while (scan_slots[index] != no_entry) {
                const auto &prior = points[scan_slots[index]];
                if (prior.xyz == xyz && scan.records[prior.offset + tag_offset] == tag)
                    break;
                index = (index + 1) & scan_mask;
            }
            if (scan_slots[index] != no_entry)
                continue;
            scan_slots[index] = static_cast<Id>(points.size());
        }
        points.push_back(point);
    }
    if (scan_slots.empty())
        return;

    const double squared_radius = radius * radius;
    const auto visit = [&](const Observation &point, double reach, const Offset *correction,
                           double residual_radius, auto use_candidate) {
        const auto limit = reach * reach;
        std::array<int32_t, 3> lower, upper;
        for (size_t axis = 0; axis < 3; ++axis) {
            const double coordinate = point.xyz[axis];
            double center = coordinate;
            double half_width = reach;
            if (correction) {
                const double displacement = (*correction)[axis];
                center -= displacement;
                // Leave room for rounding before the exact distance checks.
                const double margin = 8 * std::numeric_limits<double>::epsilon() *
                    (std::abs(coordinate) + std::abs(displacement) + residual_radius);
                half_width = residual_radius + margin;
            }
            lower[axis] = static_cast<int32_t>(std::floor((center - half_width) / cell_width));
            upper[axis] = static_cast<int32_t>(std::floor((center + half_width) / cell_width));
        }
        bool complete = true;
        const auto &home = point.cell->xyz;
        for (auto x = lower[0]; x <= upper[0]; ++x) {
            for (auto y = lower[1]; y <= upper[1]; ++y) {
                const bool home_row = x == home[0] && y == home[1];
                for (auto z = lower[2]; z <= upper[2]; ++z) {
                    const auto *bucket = home_row && z == home[2] ? point.home :
                                         find_cell(Cell{{x, y, z}, point.cell->tag});
                    if (!bucket)
                        continue;
                    complete &= bucket->count() != bucket_limit;
                    for (auto id = bucket->head; id != no_entry; id = installed[id].next) {
                        const auto &entry = installed[id];
                        Offset delta;
                        for (size_t axis = 0; axis < 3; ++axis) {
                            delta[axis] = double(point.xyz[axis]) - entry.xyz[axis];
                        }
                        if (norm_squared(delta) <= limit && !use_candidate(id, delta))
                            return false;
                    }
                }
            }
        }
        return complete;
    };

    struct Alignment {
        Offset shift{};
        double squared_residual = 0;
        size_t support = 0;
        Position anchor{};
        double sine = 0;
        double one_minus_cosine = 0;
        std::array<double, 2> lower{};
        std::array<double, 2> upper{};

        Offset correction(const Position &position) const {
            if (!sine)
                return shift;
            const auto x = double(position[0]) - anchor[0];
            const auto y = double(position[1]) - anchor[1];
            return {shift[0] + one_minus_cosine * x + sine * y,
                    shift[1] + one_minus_cosine * y - sine * x, shift[2]};
        }

        bool covers(const Position &position) const {
            return !sine || (lower[0] <= position[0] && position[0] <= upper[0] &&
                             lower[1] <= position[1] && position[1] <= upper[1]);
        }
    };
    struct Vote {
        Position position;
        Offset offset;
    };
    const auto fit_alignment = [&](double reach, bool require_majority) -> std::optional<Alignment> {
        constexpr size_t sample_limit = 192;
        constexpr size_t minimum_votes = 24;
        const auto residual_bound = squared_radius / 4;
        const auto step = std::max<size_t>(1, (points.size() + sample_limit - 1) / sample_limit);
        std::vector<std::pair<Id, size_t>> sampled_pairs;
        sampled_pairs.reserve(sample_limit);
        size_t sampled = 0;
        for (size_t i = (scan_epoch >> 2) % step; i < points.size(); i += step) {
            ++sampled;
            const auto &point = points[i];
            if (point.exact) {
                sampled_pairs.emplace_back(point.candidate, i);
                continue;
            }
            if (!point.cell)
                continue;
            size_t hits = 0;
            Id candidate = no_entry;
            const auto complete = visit(point, reach, nullptr, 0,
                                        [&](Id id, const Offset &) {
                if (installed[id].claim == (scan_epoch | exact_claim)) {
                    hits = 2;
                    return false;
                }
                candidate = id;
                return ++hits < 2;
            });
            if (complete && hits == 1)
                sampled_pairs.emplace_back(candidate, i);
        }
        std::sort(sampled_pairs.begin(), sampled_pairs.end());
        std::vector<Vote> votes;
        votes.reserve(sampled_pairs.size());
        for (size_t i = 0; i < sampled_pairs.size(); ++i) {
            const auto &[id, index] = sampled_pairs[i];
            if ((i == 0 || sampled_pairs[i - 1].first != id) &&
                (i + 1 == sampled_pairs.size() || sampled_pairs[i + 1].first != id)) {
                const auto &position = points[index].xyz;
                const auto &previous = installed[id].xyz;
                votes.push_back({position, {double(position[0]) - previous[0],
                                            double(position[1]) - previous[1],
                                            double(position[2]) - previous[2]}});
            }
        }
        if (votes.size() < minimum_votes || 2 * votes.size() < sampled)
            return std::nullopt;
        const auto fit = [&](Alignment model, bool stricter) -> std::optional<Alignment> {
            std::vector<double> component(votes.size());
            Offset median{};
            for (size_t axis = 0; axis < 3; ++axis) {
                std::transform(votes.begin(), votes.end(), component.begin(),
                               [axis, &model](const Vote &vote) {
                    return vote.offset[axis] - model.correction(vote.position)[axis];
                });
                auto middle = component.begin() + component.size() / 2;
                std::nth_element(component.begin(), middle, component.end());
                median[axis] = *middle;
            }
            model.shift = median;
            std::vector<double> residuals;
            residuals.reserve(votes.size());
            for (const auto &vote : votes) {
                const auto error = residual_squared(vote.offset, model.correction(vote.position));
                if (error <= residual_bound)
                    residuals.push_back(error);
            }
            const auto needed = stricter ? (3 * sampled + 4) / 5 :
                                (sampled + (require_majority ? 2 : 1)) / 2;
            const bool enough_support = residuals.size() >= needed;
            if (4 * residuals.size() >= 3 * votes.size() && enough_support) {
                auto percentile = residuals.begin() + (residuals.size() - 1) * 9 / 10;
                std::nth_element(residuals.begin(), percentile, residuals.end());
                // Allow a margin above observed noise while keeping the
                // residual tolerance between one quarter and half a radius.
                model.squared_residual = std::clamp(*percentile * 2.25, squared_radius / 16,
                                                    residual_bound);
                model.support = residuals.size();
                return model;
            }
            return std::nullopt;
        };
        auto translation = fit(Alignment{}, false);
        if (!align_yaw || (translation && 20 * translation->support >= 19 * sampled))
            return translation;

        std::vector<double> angles;
        angles.reserve(votes.size() * 2);
        // Long baselines attenuate position noise. Two offsets give distinct
        // pairs without a quadratic pass through all sample correspondences.
        const auto minimum_baseline = std::max(0.25, 16 * reach);
        double max_baseline_sq = 0;
        for (const auto offset : {votes.size() / 2, votes.size() / 3}) {
            for (size_t i = 0; i + offset < votes.size(); ++i) {
                const auto &a = votes[i];
                const auto &b = votes[i + offset];
                const auto x = double(b.position[0]) - a.position[0];
                const auto y = double(b.position[1]) - a.position[1];
                const auto baseline_sq = x * x + y * y;
                if (baseline_sq < minimum_baseline * minimum_baseline)
                    continue;
                const auto dx = x - (b.offset[0] - a.offset[0]);
                const auto dy = y - (b.offset[1] - a.offset[1]);
                angles.push_back(std::atan2(x * dy - y * dx, x * dx + y * dy));
                max_baseline_sq = std::max(max_baseline_sq, baseline_sq);
            }
        }
        if (angles.size() < minimum_votes)
            return translation;
        auto middle = angles.begin() + angles.size() / 2;
        std::nth_element(angles.begin(), middle, angles.end());
        const auto angle = *middle;
        constexpr double max_yaw_rad = 0.02;
        if (std::abs(angle) > max_yaw_rad || max_baseline_sq * angle * angle < squared_radius / 4)
            return translation;
        Alignment yaw;
        yaw.anchor = votes.front().position;
        yaw.sine = std::sin(angle);
        const auto half_sine = std::sin(angle / 2);
        yaw.one_minus_cosine = 2 * half_sine * half_sine;
        auto model = fit(yaw, true);
        if (!model || (translation && model->support <= translation->support + sampled / 20))
            return translation;

        // Avoid extending a local angular estimate to distant, unseen areas.
        model->lower.fill(std::numeric_limits<double>::infinity());
        model->upper.fill(-std::numeric_limits<double>::infinity());
        for (const auto &vote : votes) {
            if (residual_squared(vote.offset, model->correction(vote.position)) > residual_bound)
                continue;
            for (size_t axis = 0; axis < 2; ++axis) {
                model->lower[axis] = std::min(model->lower[axis], double(vote.position[axis]));
                model->upper[axis] = std::max(model->upper[axis], double(vote.position[axis]));
            }
        }
        for (size_t axis = 0; axis < 2; ++axis) {
            const auto padding = reach + (model->upper[axis] - model->lower[axis]) / 8;
            model->lower[axis] -= padding;
            model->upper[axis] += padding;
        }
        return model;
    };

    std::optional<Alignment> alignment;
    double fitted_range = alignment_range;
    if (align_scans && !installed.empty()) {
        alignment = fit_alignment(fitted_range, false);
        if (!alignment && fitted_range > radius) {
            // A wide window can make otherwise consistent votes ambiguous.
            // Refit once within a smaller window before using the plain radius.
            fitted_range = std::max(radius, fitted_range * 0.75);
            alignment = fit_alignment(fitted_range, true);
        }
    }

    const auto residual_radius = alignment ? std::sqrt(alignment->squared_residual) : 0.0;
    for (auto &point : points) {
        if (installed.empty() || point.exact || !point.cell)
            continue;
        const auto shift = alignment ? alignment->correction(point.xyz) : Offset{};
        const auto maximum = fitted_range + residual_radius;
        const auto corrected = alignment && alignment->covers(point.xyz) &&
            (!alignment->sine || norm_squared(shift) <= maximum * maximum);
        const auto *correction = corrected ? &shift : nullptr;
        const auto matching_range = corrected ? fitted_range : radius;
        size_t hits = 0;
        const auto complete = visit(point, matching_range, correction, residual_radius,
                                    [&](Id id, const Offset &delta) {
            if (corrected && residual_squared(delta, shift) > alignment->squared_residual)
                return true;
            auto &claim = installed[id].claim;
            ++hits;
            point.candidate = id;
            if ((claim & ~claim_mask) != scan_epoch)
                claim = scan_epoch | first_claim;
            else if (claim == (scan_epoch | first_claim))
                claim = scan_epoch | shared_claim;
            return true;
        });
        // A crowded neighborhood still contributes claims against its indexed
        // candidates, but incomplete history cannot justify dropping a point.
        if (!complete || hits != 1)
            point.candidate = no_entry;
    }

    std::array<size_t, 1 << shard_bits> additional{};
    std::vector<const Observation *> newly_queued;
    size_t index_growth = 0;
    // Reuse the scan's scratch table to reserve storage per distinct cell,
    // including the case where a single scan fills a cell many times over.
    std::fill(scan_slots.begin(), scan_slots.end(), no_entry);
    for (size_t i = 0; i < points.size(); ++i) {
        auto &point = points[i];
        if (point.exact || (point.candidate != no_entry &&
                           installed[point.candidate].claim == (scan_epoch | first_claim)))
            continue;
        newly_queued.push_back(&point);
        if (!point.cell)
            continue;
        // Buckets stay fixed until new points have been selected. Their counts
        // from the exact pass are still valid for sizing the pending updates.
        const auto primary_count = point.home ? point.home->count() : 0;
        if (primary_count == bucket_limit)
            continue;
        const auto hash = cell_hash(*point.cell);
        auto index = static_cast<size_t>(hash) & scan_mask;
        while (scan_slots[index] != no_entry && points[scan_slots[index]].cell != point.cell)
            index = (index + 1) & scan_mask;
        if (scan_slots[index] == no_entry) {
            scan_slots[index] = static_cast<Id>(i);
            point.cell_count = static_cast<uint8_t>(primary_count);
            if (!primary_count)
                ++additional[shard_for(hash)];
        }
        auto &cell_count = points[scan_slots[index]].cell_count;
        if (cell_count < bucket_limit) {
            ++cell_count;
            ++index_growth;
            point.index_update = true;
        }
    }

    // Reserve before publishing any positions so this scan stays atomic.
    auto next = installed.size();
    const auto required = next + index_growth;
    if (required > no_entry)
        throw std::length_error("registered map exceeds revisit index capacity");
    for (size_t i = 0; i < cells.size(); ++i)
        reserve_cells(cells[i], cells[i].occupied + additional[i]);
    const auto queued = pending.size() + packed_stride * newly_queued.size();
    if (queued > pending.capacity())
        pending.reserve(std::max(queued, pending.capacity() * 2));
    if (index_growth)
        installed.resize(required);
    for (const auto point : newly_queued) {
        append_tagged(pending, scan.records.subspan(point->offset, scan.stride), tag_offset);
        if (!point->index_update)
            continue;
        const auto hash = cell_hash(*point->cell);
        auto &shard = cells[shard_for(hash)];
        auto &bucket = shard.buckets[slot(shard.buckets, *point->cell, hash)];
        if (bucket.head == no_entry) {
            bucket.signature = signature(*point->cell, hash);
            ++shard.occupied;
        }
        bucket.signature += bucket_increment;
        installed[next] = {point->xyz, bucket.head, 0};
        bucket.head = static_cast<Id>(next++);
    }
}

Bytes RevisitEncoder::flush() {
    if (pending.empty())
        return {};
    auto frame = encoder.encode({pending, MapUpdateEncoder::record_size});
    pending.clear();
    return frame;
}

} // namespace cloudbench
