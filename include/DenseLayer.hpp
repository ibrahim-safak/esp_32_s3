#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "TensorView.hpp"

// ---------------------------------------------------------
// BÖLÜM 1: Dallanmasız (Branchless) Bit-Maskeli ReLU
// ---------------------------------------------------------
inline float branchless_relu(float x) {
    int32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));

    const int32_t sign_mask = bits >> 31;
    bits = bits & ~sign_mask;

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// ---------------------------------------------------------
// BÖLÜM 2: Ping-Pong Uyumlu Dense (Tam Bağlı) Katman
//          Ağırlık yerleşimi: Row-Major [Out x In]
// ---------------------------------------------------------
class DenseLayer {
public:
    DenseLayer(const float* weights,
               const float* bias,
               uint16_t in_features,
               uint16_t out_features,
               bool use_relu = true)
        : weights_(weights),
          bias_(bias),
          in_features_(in_features),
          out_features_(out_features),
          use_relu_(use_relu) {}

    bool forward(const TensorView& in, TensorView& out) const {
        if (!weights_ || !bias_ || !in.valid() || !out.valid()) {
            return false;
        }
        if (in.rows != 1 || out.rows != 1 ||
            in.cols != in_features_ || out.cols != out_features_) {
            return false;
        }
        // Ping-Pong koruması: Girdi ve çıktı aynı tampon olamaz
        if (in.data_ptr == out.data_ptr) {
            return false;
        }

        for (uint16_t j = 0; j < out_features_; ++j) {
            float acc = bias_[j];

            // DÜZELTME 1: Her satır in_features_ eleman genişliğindedir
            const float* w_row =
                weights_ + (static_cast<size_t>(j) * in_features_);

            uint16_t i = 0;
            if (in.col_stride == 1) {
                const float* x = in.data_ptr;
                // 4'lü Döngü Açma (Loop Unrolling)
                for (; i + 4 <= in_features_; i += 4) {
                    acc += w_row[i]     * x[i]
                         + w_row[i + 1] * x[i + 1]
                         + w_row[i + 2] * x[i + 2]
                         + w_row[i + 3] * x[i + 3];
                }
                // Kuyruk döngüsü (In 4'ün katı değilse)
                for (; i < in_features_; ++i) {
                    acc += w_row[i] * x[i];
                }
            } else {
                // Stride != 1 olan dilimlenmiş görünümler için güvenli yol
                for (; i < in_features_; ++i) {
                    acc += w_row[i] * in.at_1d(i);
                }
            }

            if (use_relu_) {
                acc = branchless_relu(acc);
            }
            out.at_1d(j) = acc;
        }

        return true;
    }

    uint16_t in_features() const { return in_features_; }
    uint16_t out_features() const { return out_features_; }

private:
    const float* weights_ = nullptr;
    const float* bias_ = nullptr;
    uint16_t in_features_ = 0;
    uint16_t out_features_ = 0;
    bool use_relu_ = true;
};

// ---------------------------------------------------------
// BÖLÜM 3: In-Place Kararlı (Max-Shift) Softmax
// ---------------------------------------------------------
inline bool softmax_inplace(TensorView& vec) {
    if (!vec.valid() || vec.rows != 1) {
        return false;
    }

    // DÜZELTME 2: 0.0f yerine ilk elemandan başla (negatif logit koruması)
    float max_val = vec.at_1d(0);
    for (uint16_t i = 1; i < vec.cols; ++i) {
        const float v = vec.at_1d(i);
        if (v > max_val) {
            max_val = v;
        }
    }

    // Tur 2: Kaydırılmış üstel değerleri hesapla ve topla
    float sum = 0.0f;
    for (uint16_t i = 0; i < vec.cols; ++i) {
        const float e = std::exp(vec.at_1d(i) - max_val);
        vec.at_1d(i) = e;
        sum += e;
    }

    // Savunma koruması: Girdide NaN/-inf varsa sıfıra bölmeyi engelle
    if (!(sum > 0.0f)) {
        return false;
    }

    // Tur 3: Tek bölme ve ters çarpım ile normalize et
    const float inv_sum = 1.0f / sum;
    for (uint16_t i = 0; i < vec.cols; ++i) {
        vec.at_1d(i) *= inv_sum;
    }

    return true;
}