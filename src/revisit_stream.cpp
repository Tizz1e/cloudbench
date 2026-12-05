#include "cloudbench/revisit.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>

#if defined(__unix__) || defined(__APPLE__)
#include <cerrno>
#include <poll.h>
#include <unistd.h>
#endif

using namespace cloudbench;

namespace {
uint32_t parse(std::string_view text) {
    uint32_t value;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument("expected an unsigned integer argument");
    return value;
}
} // namespace

int main(int argc, char **argv) try {
    bool align = false;
    bool align_yaw = false;
    bool frame_events = false;
    bool scan_events = false;
    bool bcc = false;
    bool bcc_compact = false;
    uint32_t alignment_range = 0;
    constexpr std::string_view range_option = "--align-range-mm=";
    while (argc > 4) {
        const std::string_view option(argv[argc - 1]);
        if (option == "--align" && !align) {
            align = true;
        } else if (option == "--align-yaw" && !align_yaw) {
            align_yaw = true;
        } else if ((option == "--frame-events" || option == "--frame-events=scan") && !frame_events) {
            frame_events = true;
            scan_events = option == "--frame-events=scan";
        } else if (option == "--bcc" && !bcc) {
            bcc = true;
        } else if (option == "--bcc-compact" && !bcc_compact) {
            bcc_compact = true;
        } else if (option.starts_with(range_option) && !alignment_range) {
            alignment_range = parse(option.substr(range_option.size()));
            if (!alignment_range)
                throw std::invalid_argument("alignment range must be positive");
        } else {
            break;
        }
        --argc;
    }
    if (argc < 4 || argc > 6)
        throw std::invalid_argument(
            "cloudrevisit STRIDE RADIUS_MM GRID_MM [SCANS_PER_FRAME [FLUSH_MS]] "
            "[--align|--align-yaw] [--align-range-mm=MM] [--frame-events[=scan]] [--bcc|--bcc-compact]");
    const auto stride = parse(argv[1]);
    if (stride != 13 && stride != 19)
        throw std::invalid_argument("registered scan stride must be 13 or 19");
    const auto packing = bcc_compact ? MapPacking::morton_bcc_compact :
                         bcc ? MapPacking::morton_bcc : MapPacking::morton;
    RevisitEncoder encoder(parse(argv[2]), parse(argv[3]), align || align_yaw || alignment_range,
                           alignment_range, packing, align_yaw);
    const auto scans_per_frame = argc >= 5 ? parse(argv[4]) : 1;
    const auto flush_ms = argc == 6 ? parse(argv[5]) : 0;
    if (!scans_per_frame)
        throw std::invalid_argument("scans per frame must be positive");
    using Clock = std::chrono::steady_clock;
    std::optional<Clock::time_point> deadline;
    uint32_t queued_scans = 0;
    uint64_t observed = 0, first_observation = 0, completed_scans = 0;
    const auto flush = [&] {
        auto frame = encoder.flush();
        if (!frame.empty()) {
            if (frame_events) {
                std::cerr << "frame " << first_observation << ' ' << observed;
                if (scan_events)
                    std::cerr << ' ' << completed_scans;
                std::cerr << '\n';
            }
            std::cout.write(reinterpret_cast<const char *>(frame.data()), frame.size()).flush();
            if (!std::cout)
                throw std::runtime_error("output error");
        }
        queued_scans = 0;
        deadline.reset();
    };

    const auto read_exact = [&](std::span<uint8_t> destination) -> size_t {
        if (destination.empty())
            return 0;
#if defined(__unix__) || defined(__APPLE__)
        size_t offset = 0;
        while (offset < destination.size()) {
            if (deadline) {
                const auto time_left = std::chrono::ceil<std::chrono::milliseconds>(
                    *deadline - Clock::now()).count();
                if (time_left <= 0) {
                    flush();
                    continue;
                }
                pollfd input{STDIN_FILENO, POLLIN, 0};
                const auto wait = static_cast<int>(
                    std::min<int64_t>(time_left, std::numeric_limits<int>::max()));
                const auto ready = poll(&input, 1, wait);
                if (ready == 0 || (ready < 0 && errno == EINTR))
                    continue;
                if (ready < 0)
                    throw std::runtime_error("registered scan input wait error");
            }
            const auto received = read(STDIN_FILENO, destination.data() + offset,
                                       destination.size() - offset);
            if (received == 0)
                break;
            if (received < 0 && errno == EINTR)
                continue;
            if (received < 0)
                throw std::runtime_error("registered scan input error");
            offset += static_cast<size_t>(received);
        }
        return offset;
#else
        std::cin.read(reinterpret_cast<char *>(destination.data()), destination.size());
        if (std::cin.bad())
            throw std::runtime_error("registered scan input error");
        return std::cin.gcount();
#endif
    };
#if !defined(__unix__) && !defined(__APPLE__)
    if (flush_ms)
        throw std::invalid_argument("flush milliseconds require POSIX input polling");
#endif
    Bytes scan;
    for (;;) {
        std::array<uint8_t, 4> prefix{};
        const auto received = read_exact(prefix);
        if (received == 0)
            break;
        if (received != prefix.size())
            throw std::runtime_error("short registered scan count");
        uint32_t count = 0;
        for (unsigned byte = 0; byte < prefix.size(); ++byte)
            count |= uint32_t(prefix[byte]) << (8 * byte);
        if (count > RevisitEncoder::max_update_bytes / stride)
            throw std::invalid_argument("registered scan exceeds 64 MiB");
        scan.resize(size_t(count) * stride);
        if (read_exact(scan) != scan.size())
            throw std::runtime_error("short registered scan payload");
        const auto ready = Clock::now();
        if (count * MapUpdateEncoder::record_size >
            RevisitEncoder::max_update_bytes - encoder.pending_bytes())
            flush();
        const auto was_empty = encoder.pending_bytes() == 0;
        encoder.queue_scan({scan, stride});
        if (was_empty && encoder.pending_bytes()) {
            first_observation = observed;
            if (flush_ms)
                deadline = ready + std::chrono::milliseconds(flush_ms);
        }
        observed += count;
        ++completed_scans;
        if (++queued_scans == scans_per_frame || (deadline && *deadline <= Clock::now()))
            flush();
    }
    if (queued_scans)
        flush();
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
