#include "cloudbench/cloudbench.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
using namespace cloudbench;
void require(bool ok) {
    if (!ok)
        throw std::runtime_error("check failed");
}
template <class F> void rejects(F f) {
    try {
        f();
    } catch (const std::exception &) {
        return;
    }
    require(false);
}
int main() {
    RawCodec raw;
    ZstdCodec zstd;
    DeltaCodec delta;
    DedupCodec dedup;
    MillimeterCodec mm;
    LivoxRayCodec ray;
    const Codec *codecs[] = {&raw, &zstd, &delta, &mm, &dedup, &ray};
    Bytes records(19 * 11, 0xff);
    for (unsigned i = 0; i < 11; ++i)
        records[i * 19 + 18] = i;
    for (auto c : codecs) {
        auto empty = c->encode({{}, 19});
        require(c->decode(empty).records.empty());
        auto f = c->encode({records, 19});
        require(frame_size(View(f).first(24)) == f.size());
        auto d = c->decode(f);
        require(d.input_count == 11 && d.stride == 19);
        if ((c->fidelity() == Fidelity::ordered_subset)) {
            Bytes expected(records.begin(), records.begin() + 19);
            expected.insert(expected.end(), records.begin() + 57,
                            records.end());
            require(d.records == expected);
        } else
            require(d.records == records);
        f.pop_back();
        rejects([&] { (void)c->decode(f); });
        rejects([&] { (void)c->encode({View(records).first(17), 19}); });
        Settings s;
        s.batch_points = 5;
        s.repeats = 1;
        auto m = benchmark(*c, {records, 19}, s);
        require(m.frames == 3 && m.points == 11 &&
                m.retained ==
                    ((c->fidelity() == Fidelity::ordered_subset) ? 9 : 11));
        require(m.new_xyz == 0 && m.lost_xyz == 0 && m.queue_peak_ms >= 0);
        require(std::abs(m.required_mbps - m.bits_per_point * .06) < 1e-8);
        if (c == &raw)
            require(m.frame_bytes == records.size() + 24 * 3);
    }
    auto fr = delta.encode({records, 19});
    rejects([&] { (void)zstd.decode(fr); });
    fr[12] = 0;
    rejects([&] { (void)delta.decode(fr); });
}
