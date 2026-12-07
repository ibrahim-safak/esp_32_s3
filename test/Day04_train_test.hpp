#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "MicroAutograd.hpp"
#include "StaticArena.hpp"
#include "TensorView.hpp"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"

namespace day04_detail {

inline bool approx_eq(float a, float b, float eps = 1e-4f) {
    return std::isfinite(a) && std::fabs(a - b) <= eps;
}

inline uint16_t argmax_1d(const TensorView& v) {
    uint16_t best_idx = 0;
    float best_val = v.at_1d(0);
    for (uint16_t i = 1; i < v.cols; ++i) {
        if (v.at_1d(i) > best_val) {
            best_val = v.at_1d(i);
            best_idx = i;
        }
    }
    return best_idx;
}

}  // namespace day04_detail

inline void run_day04_train_test() {
    static const char* TAG = "MODUL4_TRAIN";

    // StaticArena DRAM (.bss) bölgesinde yaşar (0 malloc)
    static StaticArena<65536> g_arena;
    g_arena.reset();

    // Flash (DROM) başlangıç tohumları — yalnızca eğitim başında 1 kez SRAM'e kopyalanır
    static constexpr float kInitW1[4] = {0.5f, -1.0f, 1.0f, 0.5f};
    static constexpr float kInitB1[2] = {0.5f, -0.5f};
    static constexpr float kInitW2[4] = {2.0f, 1.0f, -1.0f, 2.0f};
    static constexpr float kInitB2[2] = {0.0f, -1.0f};

    static constexpr float kXorX[4][2] = {
        {0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}};
    static constexpr uint16_t kXorY[4] = {0, 1, 1, 0};

    static constexpr float kXorInitW1[8] = {
         0.8f,  0.8f,
        -0.8f,  0.8f,
         0.8f, -0.8f,
        -0.5f, -0.5f};
    static constexpr float kXorInitB1[4] = {-0.2f, 0.1f, 0.1f, 0.9f};
    static constexpr float kXorInitW2[8] = {
         0.6f, -0.5f, -0.5f,  0.6f,
        -0.6f,  0.5f,  0.5f, -0.6f};
    static constexpr float kXorInitB2[2] = {0.0f, 0.0f};

    const size_t free_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    // =========================================================================
    // TEST 1: 2 -> 2 -> 2 Altın-Referans (1 Adım) ve 136 B 3-Bölgeli Arena
    // =========================================================================
    // Bölge 1: Kalıcı Parametreler [0..63 B]
    float* w1 = g_arena.alloc<float>(4);      // +0 B   (16 B)
    float* b1 = g_arena.alloc<float>(2);      // +16 B  (8 B + 8 B pad)
    float* w2 = g_arena.alloc<float>(4);      // +32 B  (16 B)
    float* b2 = g_arena.alloc<float>(2);      // +48 B  (8 B + 8 B pad)
    // Bölge 2: İleri Aktivasyon Bandı [64..111 B]
    float* x_buf  = g_arena.alloc<float>(2);  // +64 B  (8 B + 8 B pad)
    float* a1_buf = g_arena.alloc<float>(2);  // +80 B  (8 B + 8 B pad)
    float* p_buf  = g_arena.alloc<float>(2);  // +96 B  (8 B + 8 B pad)
    // Bölge 3: Geri Hata Tamponları [112..135 B] -> Toplam 136 B
    float* d2_buf = g_arena.alloc<float>(2);  // +112 B (8 B + 8 B pad)
    float* d1_buf = g_arena.alloc<float>(2);  // +128 B (8 B)

    if (!w1 || !b1 || !w2 || !b2 || !x_buf || !a1_buf || !p_buf || !d2_buf || !d1_buf) {
        ESP_LOGE(TAG, "Test 1 arena tahsisi basarisiz!");
        return;
    }

    const size_t peak_test1 = g_arena.peak_bytes();

    std::memcpy(w1, kInitW1, sizeof(kInitW1));
    std::memcpy(b1, kInitB1, sizeof(kInitB1));
    std::memcpy(w2, kInitW2, sizeof(kInitW2));
    std::memcpy(b2, kInitB2, sizeof(kInitB2));
    x_buf[0] = 1.0f;
    x_buf[1] = 2.0f;

    TensorView view_x  = TensorView::make_1d(x_buf, 2);
    TensorView view_a1 = TensorView::make_1d(a1_buf, 2);
    TensorView view_p  = TensorView::make_1d(p_buf, 2);
    TensorView view_d2 = TensorView::make_1d(d2_buf, 2);
    TensorView view_d1 = TensorView::make_1d(d1_buf, 2);

    TrainableDenseLayer l1(w1, b1, 2, 2, true);
    TrainableDenseLayer l2(w2, b2, 2, 2, false);

    // Aliasing korumaları: delta_in, delta_out veya in ile çakışamaz
    const bool alias_guard_ok =
        !l2.backward_inplace_sgd(view_a1, view_d2, &view_d2, 0.1f, true) &&
        !l2.backward_inplace_sgd(view_a1, view_d2, &view_a1, 0.1f, true);

    // t=0..t=1: İleri Yayılım + Softmax
    l1.forward(view_x, view_a1);
    l2.forward(view_a1, view_p);
    softmax_inplace(view_p);

    // t=2: Kayıp ve delta2 = p - t (Hedef = Sınıf 0)
    const float loss_before = fused_softmax_ce_backward(view_p, 0, view_d2);

    // t=3..t=5: Geri Hata Aktarımı + In-Place SGD (lr = 0.1f)
    const bool bw2_ok = l2.backward_inplace_sgd(view_a1, view_d2, &view_d1, 0.1f, true);
    const bool bw1_ok = l1.backward_inplace_sgd(view_x, view_d1, nullptr, 0.1f, false);

    // Güncel ağırlıklarla tekrar ileri tur (Öğrenme kanıtı)
    l1.forward(view_x, view_a1);
    l2.forward(view_a1, view_p);
    softmax_inplace(view_p);

    // Arena reset() edilmeden önce Test 1 çıktılarını Stack'e kaydet
    const float p0_after = view_p.at_1d(0);
    const float p1_after = view_p.at_1d(1);
    const float loss_after = -std::log(p0_after < 1e-7f ? 1e-7f : p0_after);

    const bool golden_ok =
        bw2_ok && bw1_ok &&
        day04_detail::approx_eq(loss_before, 0.97408f) &&
        day04_detail::approx_eq(view_d1.at_1d(0), 0.00000f) &&  // Ölü N0 ReLU kapısı
        day04_detail::approx_eq(view_d1.at_1d(1), 0.62246f) &&
        day04_detail::approx_eq(w2[1], 1.09337f) &&
        day04_detail::approx_eq(w1[2], 0.93775f) &&
        day04_detail::approx_eq(p0_after, 0.55190f) &&
        day04_detail::approx_eq(p1_after, 0.44810f) &&
        day04_detail::approx_eq(loss_after, 0.59440f);

    // =========================================================================
    // TEST 2: Cihaz Üzerinde XOR Eğitimi (2 -> 4 -> 2, 300 Epoch, 176 B)
    // =========================================================================
    g_arena.reset();

    float* xw1 = g_arena.alloc<float>(8);  // 32 B
    float* xb1 = g_arena.alloc<float>(4);  // 16 B
    float* xw2 = g_arena.alloc<float>(8);  // 32 B
    float* xb2 = g_arena.alloc<float>(2);  // 8 B + 8 B pad
    float* xx  = g_arena.alloc<float>(2);  // 8 B + 8 B pad
    float* xa1 = g_arena.alloc<float>(4);  // 16 B
    float* xp  = g_arena.alloc<float>(2);  // 8 B + 8 B pad
    float* xd2 = g_arena.alloc<float>(2);  // 8 B + 8 B pad
    float* xd1 = g_arena.alloc<float>(4);  // 16 B -> Toplam 176 B

    if (!xw1 || !xb1 || !xw2 || !xb2 || !xx || !xa1 || !xp || !xd2 || !xd1) {
        ESP_LOGE(TAG, "Test 2 XOR arena tahsisi basarisiz!");
        return;
    }

    const size_t xor_used_bytes = g_arena.used_bytes();

    std::memcpy(xw1, kXorInitW1, sizeof(kXorInitW1));
    std::memcpy(xb1, kXorInitB1, sizeof(kXorInitB1));
    std::memcpy(xw2, kXorInitW2, sizeof(kXorInitW2));
    std::memcpy(xb2, kXorInitB2, sizeof(kXorInitB2));

    TensorView vx  = TensorView::make_1d(xx, 2);
    TensorView va1 = TensorView::make_1d(xa1, 4);
    TensorView vp  = TensorView::make_1d(xp, 2);
    TensorView vd2 = TensorView::make_1d(xd2, 2);
    TensorView vd1 = TensorView::make_1d(xd1, 4);

    TrainableDenseLayer xl1(xw1, xb1, 2, 4, true);
    TrainableDenseLayer xl2(xw2, xb2, 4, 2, false);

    // Epoch 0 değerlendirmesi (Eğitim öncesi)
    float xor_loss_init = 0.0f;
    int xor_acc_init = 0;
    for (int s = 0; s < 4; ++s) {
        xx[0] = kXorX[s][0];
        xx[1] = kXorX[s][1];
        xl1.forward(vx, va1);
        xl2.forward(va1, vp);
        softmax_inplace(vp);
        if (day04_detail::argmax_1d(vp) == kXorY[s]) {
            ++xor_acc_init;
        }
        const float p_y = vp.at_1d(kXorY[s]);
        xor_loss_init += -std::log(p_y < 1e-7f ? 1e-7f : p_y);
    }
    xor_loss_init *= 0.25f;

    // 300 Epoch x 4 Örnek = 1.200 In-Place SGD adımı (g_arena.reset() YOK!)
    static constexpr int kXorEpochs = 300;
    static constexpr float kXorLr = 0.15f;
    const int64_t t_xor_start = esp_timer_get_time();

    for (int ep = 0; ep < kXorEpochs; ++ep) {
        for (int s = 0; s < 4; ++s) {
            xx[0] = kXorX[s][0];
            xx[1] = kXorX[s][1];
            xl1.forward(vx, va1);
            xl2.forward(va1, vp);
            softmax_inplace(vp);
            fused_softmax_ce_backward(vp, kXorY[s], vd2);
            xl2.backward_inplace_sgd(va1, vd2, &vd1, kXorLr, true);
            xl1.backward_inplace_sgd(vx, vd1, nullptr, kXorLr, false);
        }
    }

    const int64_t xor_train_us = esp_timer_get_time() - t_xor_start;

    // Eğitim sonrası XOR doğrulaması
    float xor_loss_final = 0.0f;
    int xor_acc_final = 0;
    float xor_probs[4] = {};
    for (int s = 0; s < 4; ++s) {
        xx[0] = kXorX[s][0];
        xx[1] = kXorX[s][1];
        xl1.forward(vx, va1);
        xl2.forward(va1, vp);
        softmax_inplace(vp);
        if (day04_detail::argmax_1d(vp) == kXorY[s]) {
            ++xor_acc_final;
        }
        const float p_y = vp.at_1d(kXorY[s]);
        xor_probs[s] = p_y;
        xor_loss_final += -std::log(p_y < 1e-7f ? 1e-7f : p_y);
    }
    xor_loss_final *= 0.25f;

    const bool xor_ok = (xor_acc_final == 4) && (xor_loss_final < 0.01f);

    // =========================================================================
    // TEST 3: 64 -> 16 -> 8 -> 4 Tam Eğitim Profili (Delta Ping-Pong: 5.312 B)
    // =========================================================================
    g_arena.reset();

    float* bw1 = g_arena.alloc<float>(16 * 64);  // 4096 B
    float* bb1 = g_arena.alloc<float>(16);       // 64 B
    float* bw2 = g_arena.alloc<float>(8 * 16);   // 512 B
    float* bb2 = g_arena.alloc<float>(8);        // 32 B
    float* bw3 = g_arena.alloc<float>(4 * 8);    // 128 B
    float* bb3 = g_arena.alloc<float>(4);        // 16 B  (Parametre: 4848 B)

    float* bx  = g_arena.alloc<float>(64);       // 256 B
    float* ba1 = g_arena.alloc<float>(16);       // 64 B
    float* ba2 = g_arena.alloc<float>(8);        // 32 B
    float* bp  = g_arena.alloc<float>(4);        // 16 B  (Forward Tape: 368 B)

    // Delta Ping-Pong: Yalnızca 2 tampon (delta_a: 64 B, delta_b: 32 B = 96 B)
    float* bda = g_arena.alloc<float>(16);       // 64 B  (L3 çıktı + L1 girdi)
    float* bdb = g_arena.alloc<float>(8);        // 32 B  (L2 girdi) -> Toplam 5312 B

    if (!bw1 || !bb1 || !bw2 || !bb2 || !bw3 || !bb3 ||
        !bx || !ba1 || !ba2 || !bp || !bda || !bdb) {
        ESP_LOGE(TAG, "Test 3 buyuk ag arena tahsisi basarisiz!");
        return;
    }

    const size_t bench_used_bytes = g_arena.used_bytes();

    // Deterministik küçük başlangıç ağırlıkları
    for (size_t i = 0; i < 16 * 64; ++i) bw1[i] = 0.02f;
    for (size_t i = 0; i < 16; ++i)      bb1[i] = 0.01f;
    for (size_t i = 0; i < 8 * 16; ++i)  bw2[i] = 0.05f;
    for (size_t i = 0; i < 8; ++i)       bb2[i] = 0.01f;
    for (size_t i = 0; i < 4 * 8; ++i)   bw3[i] = 0.05f;
    for (size_t i = 0; i < 4; ++i)       bb3[i] = 0.0f;
    for (size_t i = 0; i < 64; ++i)      bx[i]  = 0.5f;

    TensorView vbx  = TensorView::make_1d(bx, 64);
    TensorView vba1 = TensorView::make_1d(ba1, 16);
    TensorView vba2 = TensorView::make_1d(ba2, 8);
    TensorView vbp  = TensorView::make_1d(bp, 4);

    // Delta Ping-Pong görünümleri: d3(A) -> d2(B) -> d1(A)
    TensorView vbd3 = TensorView::make_1d(bda, 4);
    TensorView vbd2 = TensorView::make_1d(bdb, 8);
    TensorView vbd1 = TensorView::make_1d(bda, 16);

    TrainableDenseLayer bl1(bw1, bb1, 64, 16, true);
    TrainableDenseLayer bl2(bw2, bb2, 16, 8, true);
    TrainableDenseLayer bl3(bw3, bb3, 8, 4, false);

    volatile float loss_sink = 0.0f;

    // 10 turluk Warm-Up (Flash Cache ısıtma)
    for (int w = 0; w < 10; ++w) {
        bl1.forward(vbx, vba1);
        bl2.forward(vba1, vba2);
        bl3.forward(vba2, vbp);
        softmax_inplace(vbp);
        loss_sink = fused_softmax_ce_backward(vbp, 2, vbd3);
        bl3.backward_inplace_sgd(vba2, vbd3, &vbd2, 0.01f, true);
        bl2.backward_inplace_sgd(vba1, vbd2, &vbd1, 0.01f, true);
        bl1.backward_inplace_sgd(vbx, vbd1, nullptr, 0.01f, false);
    }

    // 200 tam eğitim adımı hız ölçümü
    static constexpr int kBenchSteps = 200;
    const int64_t t_bench_start = esp_timer_get_time();

    for (int step = 0; step < kBenchSteps; ++step) {
        bl1.forward(vbx, vba1);
        bl2.forward(vba1, vba2);
        bl3.forward(vba2, vbp);
        softmax_inplace(vbp);
        loss_sink = fused_softmax_ce_backward(vbp, 2, vbd3);
        bl3.backward_inplace_sgd(vba2, vbd3, &vbd2, 0.01f, true);
        bl2.backward_inplace_sgd(vba1, vbd2, &vbd1, 0.01f, true);
        bl1.backward_inplace_sgd(vbx, vbd1, nullptr, 0.01f, false);
    }

    const int64_t bench_total_us = esp_timer_get_time() - t_bench_start;
    const float bench_avg_us =
        static_cast<float>(bench_total_us) / static_cast<float>(kBenchSteps);

    const size_t free_after = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    const long free_diff = static_cast<long>(free_after) - static_cast<long>(free_before);

    // =========================================================================
    // SERİ MONİTÖR RAPORU
    // =========================================================================
    ESP_LOGI(TAG, "=== MODUL 4: MICRO-AUTOGRAD & IN-PLACE SGD DOGRULAMA ===");
    ESP_LOGI(TAG, "Test 1 Arena Zirvesi         : %zu B (Hedef: 136 B)", peak_test1);
    ESP_LOGI(TAG, "Backward Aliasing Korumasi   : %s", alias_guard_ok ? "DOGRULANDI" : "HATA");
    ESP_LOGI(TAG, "1 Adim Kayip (0.974->0.594)  : %.5f -> %.5f", loss_before, loss_after);
    ESP_LOGI(TAG, "1 Adim Olasilik [0.552,0.448]: [%.5f, %.5f]", p0_after, p1_after);
    ESP_LOGI(TAG, "Test 1 Altin-Referans        : %s", golden_ok ? "DOGRULANDI" : "HATA");
    ESP_LOGI(TAG, "--------------------------------------------------------");
    ESP_LOGI(TAG, "XOR Arena Kullanimi          : %zu B (Hedef: 176 B)", xor_used_bytes);
    ESP_LOGI(TAG, "XOR Egitim Oncesi -> Sonrasi : Acc %d/4 -> %d/4 | Loss %.5f -> %.5f",
             xor_acc_init, xor_acc_final, xor_loss_init, xor_loss_final);
    ESP_LOGI(TAG, "XOR Dogru Sinif Guveni       : [%.4f, %.4f, %.4f, %.4f]",
             xor_probs[0], xor_probs[1], xor_probs[2], xor_probs[3]);
    ESP_LOGI(TAG, "XOR 300 Epoch (1200 adim)    : %lld us -> %s",
             static_cast<long long>(xor_train_us), xor_ok ? "DOGRULANDI" : "HATA");
    ESP_LOGI(TAG, "--------------------------------------------------------");
    ESP_LOGI(TAG, "64->16->8->4 Egitim Arenasi  : %zu B (Hedef: 5312 B, 0 B dW)", bench_used_bytes);
    ESP_LOGI(TAG, "Warm-Cache Hiz (200 adim)    : %lld us (Ort: %.2f us / adim, L=%.4f)",
             static_cast<long long>(bench_total_us), bench_avg_us,
             static_cast<float>(loss_sink));
    ESP_LOGI(TAG, "Bos DRAM Fark                : %ld B", free_diff);

    ESP_LOGI(TAG, "=== MODUL 4 TEST SONUCU ===");
}