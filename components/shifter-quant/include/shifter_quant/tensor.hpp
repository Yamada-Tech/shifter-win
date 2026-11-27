// SPDX-License-Identifier: Apache-2.0
#ifndef SHIFTER_QUANT_TENSOR_HPP
#define SHIFTER_QUANT_TENSOR_HPP
#include "shifter_quant.h"
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>
namespace shifter_quant {
inline void check(shq_status status) {
    if (status != SHQ_OK)
        throw std::runtime_error(shq_status_string(status));
}
class Tensor {
    shq_codec codec_;
    size_t rows_, columns_;
    std::vector<uint8_t> data_;
    std::vector<uint16_t> out_, in_, signs_;
    std::vector<shq_scale_segment> segments_;

  public:
    Tensor(shq_codec codec, size_t rows, size_t columns, const std::vector<int8_t> &base,
           const std::vector<int8_t> &groups)
        : codec_(codec), rows_(rows), columns_(columns) {
        size_t bytes = 0;
        check(shq_packed_size(codec, rows, columns, &bytes));
        data_.resize(bytes);
        check(shq_pack(codec, rows, columns, base.data(), base.size(), groups.data(), groups.size(),
                       data_.data(), bytes));
        out_.assign(rows, 0x3f80);
        in_.assign(columns, 0x3f80);
        segments_.push_back({0, rows, 0});
    }
    shq_matrix_view view() const {
        shq_matrix_view m{};
        m.struct_size = sizeof(m);
        m.codec = codec_;
        m.rows = rows_;
        m.columns = columns_;
        m.data = data_.data();
        m.data_bytes = data_.size();
        m.scale_out = out_.data();
        m.scale_out_count = out_.size();
        m.scale_in = in_.data();
        m.scale_in_count = in_.size();
        m.scale_in_rows = in_.size() / columns_;
        m.segments = segments_.data();
        m.segment_count = segments_.size();
        m.signs = signs_.empty() ? nullptr : signs_.data();
        m.signs_count = signs_.size();
        return m;
    }
    const std::vector<uint8_t> &data() const noexcept { return data_; }
    void set_companions(std::vector<uint16_t> out, std::vector<uint16_t> in,
                        std::vector<shq_scale_segment> segments, std::vector<uint16_t> signs = {}) {
        Tensor candidate = *this;
        candidate.out_ = std::move(out);
        candidate.in_ = std::move(in);
        candidate.segments_ = std::move(segments);
        candidate.signs_ = std::move(signs);
        candidate.validate();
        *this = std::move(candidate);
    }
    std::vector<int8_t> operands() const {
        std::vector<int8_t> result(rows_ * columns_);
        check(shq_decode_i8(codec_, rows_, columns_, data_.data(), data_.size(), result.data(),
                            result.size()));
        return result;
    }
    void validate() const {
        const auto m = view();
        check(shq_validate_matrix(&m));
    }
    std::vector<float> dequantize() const {
        std::vector<float> result(rows_ * columns_);
        const auto m = view();
        check(shq_dequantize_f32(&m, result.data(), result.size()));
        return result;
    }
};
} // namespace shifter_quant
#endif
