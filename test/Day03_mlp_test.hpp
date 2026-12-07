#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "DenseLayer.hpp"
#include "StaticArena.hpp"
#include "TensorView.hpp"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"

namespace day03_detail {

// Derleme anında Flash (DROM .rodata) içine gömülen deterministik ağırlık üretici
// Her çıktı nöronu j satırındaki tüm ağırlıklar: (j + 1) * 0.01f
template <uint16_t Out, uint16_t In>
constexpr std::array<float, static_cast<size_t>(Out) * In> make_row_pattern_weights() {
    std::array<float, static_cast<size_t>(Out) * In> w{};
    for (uint16_t j = 0; j < Out; ++j) {
        const float val = static_cast<float>(j + 1) * 0.01f;
        for (uint16_t i = 0; i < In; ++i) {
            w[static_cast<size_t>(j) * In + i] = val;
        }
    }
    return w;
}

inline bool approx_eq(float a, float b, float eps = 1e-4f) {
    return std::isfinite(a) && std::fabs(a - b) <= eps;
}

}  // namespace day03_detail

inline void run_day03_mlp_test() {
    static const char* TAG = "MODUL3_MLP";

    // StaticArena DRAM (.bss) bölgesinde yaşar (Stack'i tüketmez)
    static StaticArena<65536> g_arena;
    g_arena.reset();

    // --- DROM (Flash .rodata) Sabit Ağırlıkları: 0 Byte DRAM ---
    alignas(16) static constexpr float kW1[4] = {0.5f, -1.0f, 1.0f, 0.5f};
    alignas(16) static constexpr float kB1[2] = {0.5f, -0.5f};
    alignas(16) static constexpr float kW2[4] = {2.0f, 1.0f, -1.0f, 2.0f};
    alignas(16) static constexpr float kB2[2] = {0.0f, -1.0f};

    // 3 Katmanlı (64 -> 16 -> 8 -> 4) Ping-Pong Benchmark Ağırlıkları (DROM)
    alignas(16) static constexpr auto kBenchW1 =
        day03_detail::make_row_pattern_weights<16, 64>();
    alignas(16) static constexpr std::array<float, 16> kBenchB1{};
    alignas(16) static constexpr auto kBenchW2 =
        day03_detail::make_row_pattern_weights<8, 16>();
    alignas(16) static constexpr std::array<float, 8> kBenchB2{};
    alignas(16) static constexpr auto kBenchW3 =
        day03_detail::make_row_pattern_weights<4, 8>();
    alignas(16) static constexpr std::array<float, 4> kBenchB3{};

    const size_t free_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    // =========================================================================
    // TEST 1: 2 -> 2 -> 2 Altın-Referans ve 40 B Arena Zirvesi
    // =========================================================================
    float* x_buf = g_arena.alloc<float>(2);  // +0 B  (8 B + 8 B pad)
    float* a_buf = g_arena.alloc<float>(2);  // +16 B (8 B + 8 B pad)
    float* b_buf = g_arena.alloc<float>(2);  // +32 B (8 B) -> Toplam 40 B

    if (!x_buf || !a_buf || !b_buf) {
        ESP_LOGE(TAG, "Test 1 arena tahsisi basarisiz!");
        return;
    }

    x_buf[0] = 1.0f;
    x_buf[1] = 2.0f;

    TensorView view_x = TensorView::make_1d(x_buf, 2);
    TensorView view_a = TensorView::make_1d(a_buf, 2);
    TensorView view_b = TensorView::make_1d(b_buf, 2);

    const DenseLayer d1(kW1, kB1, 2, 2, true);   // ReLU acik
    const DenseLayer d2(kW2, kB2, 2, 2, false);  // Ham logits

    // Ping-Pong koruması: Aynı tampona okuma+yazma mutlaka reddedilmeli
    const bool aliasing_blocked = !d1.forward(view_a, view_a);

    const bool l1_ok = d1.forward(view_x, view_a);
    const bool l2_ok = d2.forward(view_a, view_b);

    const float z0 = view_b.at_1d(0);
    const float z1 = view_b.at_1d(1);
    const bool sm_ok = softmax_inplace(view_b);

    const bool golden_ok =
        l1_ok && l2_ok && sm_ok &&
        day03_detail::approx_eq(view_a.at_1d(0), 0.00000f) &&
        day03_detail::approx_eq(view_a.at_1d(1), 1.50000f) &&
        day03_detail::approx_eq(z0, 1.50000f) &&
        day03_detail::approx_eq(z1, 2.00000f) &&
        day03_detail::approx_eq(view_b.at_1d(0), 0.37754f) &&
        day03_detail::approx_eq(view_b.at_1d(1), 0.62246f);

    const size_t peak_test1 = g_arena.peak_bytes();

    // =========================================================================
    // TEST 2: Softmax Uç Durum Stres Testi (Underflow ve Overflow Zırhı)
    // =========================================================================
    float neg_logits[2] = {-110.0f, -112.0f};
    TensorView neg_view = TensorView::make_1d(neg_logits, 2);
    const bool neg_ok = softmax_inplace(neg_view) &&
                        day03_detail::approx_eq(neg_view.at_1d(0), 0.88080f) &&
                        day03_detail::approx_eq(neg_view.at_1d(1), 0.11920f);

    float pos_logits[3] = {100.0f, 101.0f, 100.0f};
    TensorView pos_view = TensorView::make_1d(pos_logits, 3);
    const bool pos_ok = softmax_inplace(pos_view) &&
                        day03_detail::approx_eq(pos_view.at_1d(0), 0.21194f) &&
                        day03_detail::approx_eq(pos_view.at_1d(1), 0.57612f) &&
                        day03_detail::approx_eq(pos_view.at_1d(2), 0.21194f);

    // =========================================================================
    // TEST 3: Kare Olmayan 64 -> 16 -> 8 -> 4 Ping-Pong (x -> A -> B -> A)
    // =========================================================================
    g_arena.reset();

    float* in64 = g_arena.alloc<float>(64);    // 256 B (0..255)
    float* ping_a = g_arena.alloc<float>(16);  // 64 B  (256..319)
    float* ping_b = g_arena.alloc<float>(16);  // 64 B  (320..383) -> Toplam 384 B

    if (!in64 || !ping_a || !ping_b) {
        ESP_LOGE(TAG, "Test 3 arena tahsisi basarisiz!");
        return;
    }

    for (size_t i = 0; i < 64; ++i) {
        in64[i] = 1.0f;
    }

    const TensorView bench_in = TensorView::make_1d(in64, 64);
    TensorView h1_out = TensorView::make_1d(ping_a, 16);  // Katman 1 -> A
    TensorView h2_out = TensorView::make_1d(ping_b, 8);   // Katman 2 -> B
    TensorView y_out = TensorView::make_1d(ping_a, 4);    // Katman 3 -> A (Geri dönüş!)

    const DenseLayer b1(kBenchW1.data(), kBenchB1.data(), 64, 16, true);
    const DenseLayer b2(kBenchW2.data(), kBenchB2.data(), 16, 8, true);
    const DenseLayer b3(kBenchW3.data(), kBenchB3.data(), 8, 4, false);

    // 1. Hata (in_features_ vs out_features_) donanım kanıtı:
    // Doğru satır adımında Nöron 1 = 64 * 0.02 = 1.28000 (Hatalı olsaydı 0.80000 çıkardı)
    b1.forward(bench_in, h1_out);
    const float neuron1_val = h1_out.at_1d(1);
    const bool nonsquare_ok = day03_detail::approx_eq(neuron1_val, 1.28000f);

    // 10 turluk Warm-Up (Flash Cache ısıtma)
    volatile float sink = 0.0f;
    for (int w = 0; w < 10; ++w) {
        b1.forward(bench_in, h1_out);
        b2.forward(h1_out, h2_out);
        b3.forward(h2_out, y_out);
        softmax_inplace(y_out);
        sink = y_out.at_1d(3);
    }

    // 1.000 tur sıcak önbellekli hız ölçümü (1.184 MAC + Softmax / tur)
    static constexpr int kBenchIters = 1000;
    const int64_t t_start = esp_timer_get_time();

    for (int iter = 0; iter < kBenchIters; ++iter) {
        b1.forward(bench_in, h1_out);
        b2.forward(h1_out, h2_out);
        b3.forward(h2_out, y_out);
        softmax_inplace(y_out);
        sink = y_out.at_1d(3);
    }

    const int64_t total_us = esp_timer_get_time() - t_start;
    const float avg_us = static_cast<float>(total_us) / static_cast<float>(kBenchIters);
    const float prob_sum = y_out.at_1d(0) + y_out.at_1d(1) + y_out.at_1d(2) + y_out.at_1d(3);

    const size_t used_test3 = g_arena.used_bytes();
    const size_t free_after = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    const long free_diff = static_cast<long>(free_after) - static_cast<long>(free_before);

    // =========================================================================
    // SERİ MONİTÖR RAPORU
    // =========================================================================
    ESP_LOGI(TAG, "=== MODUL 3: PING-PONG DENSE & SOFTMAX DOGRULAMA ===");
    ESP_LOGI(TAG, "DROM W1 Adresi (Flash)       : %p", static_cast<const void*>(kW1));
    ESP_LOGI(TAG, "Test 1 Arena Zirvesi         : %zu B (Hedef: 40 B)", peak_test1);
    ESP_LOGI(TAG, "Ping-Pong Aliasing Korumasi  : %s", aliasing_blocked ? "DOGRULANDI" : "HATA");
    ESP_LOGI(TAG, "----------------------------------------------------");
    ESP_LOGI(TAG, "Katman 1 (ReLU)  [0.0, 1.5]  : [%.5f, %.5f]", view_a.at_1d(0), view_a.at_1d(1));
    ESP_LOGI(TAG, "Katman 2 (Logit) [1.5, 2.0]  : [%.5f, %.5f]", z0, z1);
    ESP_LOGI(TAG, "Softmax  [0.37754, 0.62246]  : [%.5f, %.5f] -> %s",
             view_b.at_1d(0), view_b.at_1d(1), golden_ok ? "DOGRULANDI" : "HATA");
    ESP_LOGI(TAG, "----------------------------------------------------");
    ESP_LOGI(TAG, "Stres Negatif [-110, -112]   : [%.5f, %.5f] -> %s",
             neg_view.at_1d(0), neg_view.at_1d(1), neg_ok ? "DOGRULANDI" : "HATA");
    ESP_LOGI(TAG, "Stres Pozitif [100, 101, 100]: [%.5f, %.5f, %.5f] -> %s",
             pos_view.at_1d(0), pos_view.at_1d(1), pos_view.at_1d(2),
             pos_ok ? "DOGRULANDI" : "HATA");
    ESP_LOGI(TAG, "----------------------------------------------------");
    ESP_LOGI(TAG, "64->16 Noron 1 (Hedef 1.28)  : %.5f -> %s",
             neuron1_val, nonsquare_ok ? "DOGRULANDI" : "HATA");
    ESP_LOGI(TAG, "64->16->8->4 Arena Kullanimi : %zu B (Hedef: 384 B)", used_test3);
    ESP_LOGI(TAG, "64->16->8->4 Olasilik Toplam : %.5f (sink=%.5f)", prob_sum, sink);
    ESP_LOGI(TAG, "Warm-Cache Hiz (1000 tur)    : %lld us (Ort: %.2f us / cikarim)",
             static_cast<long long>(total_us), avg_us);
    ESP_LOGI(TAG, "Bos DRAM Fark                : %ld B", free_diff);
}