#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "DenseLayer.hpp"
#include "TensorView.hpp"


inline float fused_softmax_ce_backward(const TensorView& probs,
                                       uint16_t target_class,
                                       TensorView& delta_out) {
    if (!probs.valid() || !delta_out.valid()) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    if (probs.rows != 1 || delta_out.rows != 1 ||
        probs.cols != delta_out.cols || target_class >= probs.cols) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    if (probs.data_ptr == delta_out.data_ptr) {
        return std::numeric_limits<float>::quiet_NaN();
    }

    float p_true = probs.at_1d(target_class);
    if (p_true < 1e-7f) {
        p_true = 1e-7f;
    }
    const float loss = -std::log(p_true);

    for (uint16_t k = 0; k < probs.cols; ++k) {
        const float target = (k == target_class) ? 1.0f : 0.0f;
        delta_out.at_1d(k) = probs.at_1d(k) - target;
    }

    return loss;
}

class TrainableDenseLayer {
public:
    TrainableDenseLayer(float* weights,
                        float* bias,
                        uint16_t in_features,
                        uint16_t out_features,
                        bool use_relu = true)
        : weights_(weights),
          bias_(bias),
          in_features_(in_features),
          out_features_(out_features),
          use_relu_(use_relu) {}

    // İleri Yayılım: Row-Major [Out x In] Fused GEMM + Branchless ReLU
    bool forward(const TensorView& in, TensorView& out) const {
        if (!weights_ || !bias_ || !in.valid() || !out.valid()) {
            return false;
        }
        if (in.rows != 1 || out.rows != 1 ||
            in.cols != in_features_ || out.cols != out_features_) {
            return false;
        }
        if (in.data_ptr == out.data_ptr) {
            return false;
        }

        for (uint16_t j = 0; j < out_features_; ++j) {
            float acc = bias_[j];
            const float* w_row =
                weights_ + (static_cast<size_t>(j) * in_features_);

            uint16_t i = 0;
            if (in.col_stride == 1) {
                const float* x = in.data_ptr;
                for (; i + 4 <= in_features_; i += 4) {
                    acc += w_row[i]     * x[i]
                         + w_row[i + 1] * x[i + 1]
                         + w_row[i + 2] * x[i + 2]
                         + w_row[i + 3] * x[i + 3];
                }
                for (; i < in_features_; ++i) {
                    acc += w_row[i] * x[i];
                }
            } else {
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

    // Geriye Yayılım + 0-Byte dW Matrisli In-Place SGD
    bool backward_inplace_sgd(const TensorView& in,
                              const TensorView& delta_out,
                              TensorView* delta_in,
                              float learning_rate,
                              bool in_has_relu) {
        // 0. Tüm doğrulama kontrollerini bellek yazımı başlamadan yap
        if (!weights_ || !bias_ || !in.valid() || !delta_out.valid()) {
            return false;
        }
        if (in.rows != 1 || delta_out.rows != 1 ||
            in.cols != in_features_ || delta_out.cols != out_features_) {
            return false;
        }
        if (!(learning_rate > 0.0f) || !std::isfinite(learning_rate)) {
            return false;
        }
        if (delta_in != nullptr) {
            if (!delta_in->valid() || delta_in->rows != 1 ||
                delta_in->cols != in_features_) {
                return false;
            }
            if (delta_in->data_ptr == delta_out.data_ptr ||
                delta_in->data_ptr == in.data_ptr) {
                return false;
            }
        }

        
        if (delta_in != nullptr) {
            // DÜZELTME 2: Çoklu epoch birikmesini önlemek için tamponu sıfırla
            for (uint16_t i = 0; i < in_features_; ++i) {
                delta_in->at_1d(i) = 0.0f;
            }

            // Satır-öncelikli W^T * delta_out biriktirmesi (Cache dostu)
            for (uint16_t j = 0; j < out_features_; ++j) {
                const float d_j = delta_out.at_1d(j);
                const float* w_row =
                    weights_ + (static_cast<size_t>(j) * in_features_);
                for (uint16_t i = 0; i < in_features_; ++i) {
                    delta_in->at_1d(i) += w_row[i] * d_j;
                }
            }

            // ReLU türev kapısı
            if (in_has_relu) {
                for (uint16_t i = 0; i < in_features_; ++i) {
                    if (in.at_1d(i) <= 0.0f) {
                        delta_in->at_1d(i) = 0.0f;
                    }
                }
            }
        }

        
        for (uint16_t j = 0; j < out_features_; ++j) {
            const float step_j = learning_rate * delta_out.at_1d(j);
            bias_[j] -= step_j;

            float* w_row = weights_ + (static_cast<size_t>(j) * in_features_);
            for (uint16_t i = 0; i < in_features_; ++i) {
                w_row[i] -= step_j * in.at_1d(i);
            }
        }

        return true;
    }

    float* weights() { return weights_; }
    float* bias() { return bias_; }
    uint16_t in_features() const { return in_features_; }
    uint16_t out_features() const { return out_features_; }

private:
    float* weights_ = nullptr;
    float* bias_ = nullptr;
    uint16_t in_features_ = 0;
    uint16_t out_features_ = 0;
    bool use_relu_ = true;
};