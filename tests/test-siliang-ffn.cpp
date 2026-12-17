#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#undef NDEBUG
#include <cassert>

// Exercise real quantized dot products without a model file. The last tiles of
// both projections are partial. A masked CPU row must not retain old output.
static void fill_bank(ggml_tensor * bank, int seed) {
    std::vector<float> data(ggml_nelements(bank));
    std::vector<float> importance(bank->ne[0], 1.0f);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = std::sin(float((i * 43 + seed) % 521)) / 9.0f;
    }
    const size_t written = ggml_quantize_chunk(bank->type, data.data(), bank->data, 0,
            ggml_nrows(bank), bank->ne[0], importance.data());
    assert(written == ggml_nbytes(bank));
}

int main() {
    ggml_backend_load_all();
    auto cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    assert(cpu != nullptr);
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
    auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
    assert(set_threads != nullptr);

    ggml_context * ctx = ggml_init({ 8 * 1024 * 1024, nullptr, false });
    assert(ctx != nullptr);
    // Alternate gate and up projections in file order. Expert 3 reaches the
    // very last projection, where an extra full stride would exceed the bank.
    auto bank = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ2_XS, 256, 96, 8);
    fill_bank(bank, 7);
    auto gate = ggml_view_3d(ctx, bank, 256, 96, 4, bank->nb[1], 2*bank->nb[2], 0);
    auto up = ggml_view_3d(ctx, bank, 256, 96, 4, bank->nb[1], 2*bank->nb[2], bank->nb[2]);
    assert(!ggml_is_contiguous(gate) && !ggml_is_contiguous(up));
    assert(ggml_nbytes(up) + bank->nb[2] == ggml_nbytes(bank));
    auto down = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ4_NL, 96, 71, 4);
    fill_bank(down, 61);
    auto x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256);
    for (int i = 0; i < 256; ++i) {
        static_cast<float *>(x->data)[i] = std::cos(float(i));
    }

    auto ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3);
    auto ref_ids = ggml_dup_tensor(ctx, ids);
    assert(ggml_siliang_moe_ffn_supported(gate, up, down, x, ids, true));
    assert(!ggml_siliang_moe_ffn_supported(gate, up, down, x, ids, false));
    assert(!ggml_siliang_moe_ffn_supported(gate, up, gate, x, ids, true));
    auto batch = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 2);
    assert(!ggml_siliang_moe_ffn_supported(gate, up, down, batch, ids, true));

    auto g = ggml_mul_mat_id(ctx, gate, x, ref_ids);
    auto u = ggml_mul_mat_id(ctx, up, x, ref_ids);
    auto ref = ggml_mul_mat_id(ctx, down, ggml_swiglu_split(ctx, g, u), ref_ids);
    auto fused = ggml_siliang_moe_ffn(ctx, gate, up, down, x, ids);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, ref);
    ggml_build_forward_expand(graph, fused);

    const int32_t routes[][3] = { { 3, 0, 1 }, { -1, 2, -1 }, { -1, -1, -1 }, { 1, -1, 3 } };
    for (int threads : { 1, 4 }) {
        set_threads(cpu, threads);
        for (const auto & route : routes) {
            std::memcpy(ids->data, route, sizeof(route));
            for (int i = 0; i < 3; ++i) {
                static_cast<int32_t *>(ref_ids->data)[i] = route[i] < 0 ? i : route[i];
            }
            std::memset(fused->data, 0xff, ggml_nbytes(fused));
            assert(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
            for (int i = 0; i < 3; ++i) {
                bool nonzero = false;
                for (int j = 0; j < 71; ++j) {
                    const float got = static_cast<float *>(fused->data)[71*i + j];
                    const float expected = static_cast<float *>(ref->data)[71*i + j];
                    assert(std::isfinite(got) && std::isfinite(expected));
                    assert(route[i] < 0 ? got == 0.0f : std::abs(got - expected) < 1e-5f);
                    nonzero |= got != 0.0f;
                }
                assert(nonzero == (route[i] >= 0));
            }
        }
    }
    ggml_free(ctx);
    ggml_backend_free(cpu);
    ggml_quantize_free();
    return 0;
}
